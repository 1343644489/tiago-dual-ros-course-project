#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""TIAGo Dual visual grasp, cross-table transport and placement demo.

This file deliberately builds on the verified PAL-gripper grasp script.  The
single-table baseline remains untouched; this subclass resumes from its lifted
object pose, retracts to a carry pose, navigates to the neighbouring table and
places the block down.
"""

import copy
import math
import sys
import threading

import actionlib
import moveit_commander
import numpy as np
import rospy
import tf
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import (
    GetLinkState, GetModelState, SetModelState)
from geometry_msgs.msg import PoseStamped, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal

from tiago_gripper_grasp import TiagoParallelGripperGrasper


class TiagoGripperTransporter(TiagoParallelGripperGrasper):
    """Extend the proven grasp demo with carry, navigation and placement."""

    def __init__(self):
        super().__init__()

        # In small_office the pickup table is table_0 at approximately
        # (-1, -7).  The immediately neighbouring table at (-1, -9) is named
        # simply "table".  The local point mirrors the original block's offset
        # on table_0, keeping it away from the tabletop edge.
        self.destination_table = rospy.get_param(
            '~destination_table', 'table')
        self.destination_local_x = rospy.get_param(
            '~destination_local_x', -0.118)
        self.destination_local_y = rospy.get_param(
            '~destination_local_y', 0.222)

        # Coarse AMCL waypoint north of the second table, facing towards -Y.
        # Gazebo truth is used only for the same final centimetre-level base
        # refinement already used at the pickup table.
        self.place_nav_x = rospy.get_param('~place_nav_x', -1.15)
        self.place_nav_y = rospy.get_param('~place_nav_y', -8.05)
        self.place_nav_yaw = rospy.get_param(
            '~place_nav_yaw', -0.5 * math.pi)
        # The 2D laser sits below the tabletop and the stock map can regard the
        # space between table legs as traversable.  Two semantic waypoints force
        # the base around the unobstructed east side of table_0 before entering
        # the 1.2m gap between the pickup and destination tables.
        self.transport_via_x = rospy.get_param('~transport_via_x', 0.25)
        self.transport_via_y_near = rospy.get_param(
            '~transport_via_y_near', -5.80)
        self.transport_via_y_far = rospy.get_param(
            '~transport_via_y_far', -8.05)
        self.place_base_x = rospy.get_param('~place_base_x', 0.61)
        self.place_base_y = rospy.get_param('~place_base_y', 0.20)

        # A compact but IK-friendly carry pose.  It is notably closer than the
        # grasp pose while keeping the tall block above the base cover.
        # This is deliberately close to the already-proven high staging pose
        # (block x - 0.12, same lateral coordinate, z ~= 1.105m).  Reusing that
        # branch prevents the wrist from selecting a 2*pi-equivalent solution.
        self.carry_x = rospy.get_param('~carry_x', 0.49)
        self.carry_y = rospy.get_param('~carry_y', 0.20)
        self.carry_z = rospy.get_param('~carry_z', 1.105)
        self.place_hover_clearance = rospy.get_param(
            '~place_hover_clearance', 0.22)
        self.release_clearance = rospy.get_param(
            '~release_clearance', 0.008)
        # play_motion's home_left preset is not collision-aware with respect to
        # the work table.  Back the mobile base away until the destination point
        # is this far in front of base_footprint before folding the arm.
        self.post_place_stow_distance = rospy.get_param(
            '~post_place_stow_distance', 0.95)

        self.destination_pose_base = None
        self._sim_cube_local_orientation = None
        rospy.logwarn(
            f'[Transport Mode] 目标桌={self.destination_table}, '
            f'AMCL 航点=({self.place_nav_x:.2f}, {self.place_nav_y:.2f}), '
            '抓取成功后将继续执行跨桌搬运。')

    # ------------------------------------------------------------------
    # Rigid simulation grasp used during mobile transport
    # ------------------------------------------------------------------
    def _sim_grasp_follow_loop(self):
        """Follow the full gripper pose, including yaw during base turns.

        The single-table demo only needed position following.  During mobile
        transport, keeping the cube orientation fixed in world while the base
        turns makes the Gazebo finger contacts fight the pose correction.  A
        rigid grasp-relative rotation removes that visible chatter.
        """
        try:
            get_link = rospy.ServiceProxy('/gazebo/get_link_state', GetLinkState)
            set_model = rospy.ServiceProxy(
                '/gazebo/set_model_state', SetModelState)
            rate = rospy.Rate(80)
            while self._sim_grasp_following and not rospy.is_shutdown():
                base = get_link('tiago_dual::base_footprint', 'world')
                try:
                    trans, grasp_q = self.tf_listener.lookupTransform(
                        'base_footprint', self.grasp_frame, rospy.Time(0))
                except (tf.LookupException, tf.ConnectivityException,
                        tf.ExtrapolationException):
                    rate.sleep()
                    continue
                if (base.success and self._sim_cube_local_offset is not None
                        and self._sim_cube_local_orientation is not None):
                    base_q = base.link_state.pose.orientation
                    base_quat = np.asarray([
                        base_q.x, base_q.y, base_q.z, base_q.w])
                    base_rotation = tf.transformations.quaternion_matrix(
                        base_quat)[:3, :3]
                    grasp_rotation = tf.transformations.quaternion_matrix(
                        grasp_q)[:3, :3]
                    cube_base = (np.asarray(trans)
                                 + grasp_rotation.dot(
                                     self._sim_cube_local_offset))
                    cube_world = (base_rotation.dot(cube_base)
                                  + np.asarray([
                                      base.link_state.pose.position.x,
                                      base.link_state.pose.position.y,
                                      base.link_state.pose.position.z]))

                    world_grasp_q = tf.transformations.quaternion_multiply(
                        base_quat, grasp_q)
                    cube_q = tf.transformations.quaternion_multiply(
                        world_grasp_q,
                        self._sim_cube_local_orientation)
                    cube_q = cube_q / np.linalg.norm(cube_q)

                    state = ModelState()
                    state.model_name = 'my_target_cube'
                    state.reference_frame = 'world'
                    state.pose.position.x = cube_world[0]
                    state.pose.position.y = cube_world[1]
                    state.pose.position.z = cube_world[2]
                    state.pose.orientation.x = cube_q[0]
                    state.pose.orientation.y = cube_q[1]
                    state.pose.orientation.z = cube_q[2]
                    state.pose.orientation.w = cube_q[3]
                    set_model(state)
                rate.sleep()
        except (rospy.ROSException, rospy.ServiceException) as exc:
            rospy.logwarn(f'[Transport Grasp Assist] 跟随线程停止: {exc}')
            self._sim_grasp_following = False

    def start_sim_grasp_assist(self):
        if not self.use_sim_grasp_assist:
            return False
        cube_world = self.get_sim_object_pose()
        cube_base = self.get_sim_object_pose_base()
        if cube_world is None or cube_base is None:
            return False
        try:
            trans, grasp_q = self.tf_listener.lookupTransform(
                'base_footprint', self.grasp_frame, rospy.Time(0))
            base = rospy.ServiceProxy(
                '/gazebo/get_link_state', GetLinkState)(
                    'tiago_dual::base_footprint', 'world')
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException, rospy.ServiceException):
            return False
        if not base.success:
            return False

        cube_xyz = np.asarray([
            cube_base.pose.position.x,
            cube_base.pose.position.y,
            cube_base.pose.position.z])
        delta = cube_xyz - np.asarray(trans)
        distance = float(np.linalg.norm(delta))
        if distance > 0.080:
            rospy.logerr(
                f'[Transport Grasp Assist] 方块距夹爪中心 {distance:.3f}m，'
                '超出 0.080m 捕获区。')
            return False

        grasp_rotation = tf.transformations.quaternion_matrix(
            grasp_q)[:3, :3]
        self._sim_cube_local_offset = grasp_rotation.T.dot(delta)

        base_q = base.link_state.pose.orientation
        base_quat = np.asarray([base_q.x, base_q.y, base_q.z, base_q.w])
        world_grasp_q = tf.transformations.quaternion_multiply(
            base_quat, grasp_q)
        cube_quat = np.asarray([
            cube_world.orientation.x, cube_world.orientation.y,
            cube_world.orientation.z, cube_world.orientation.w])
        self._sim_cube_local_orientation = (
            tf.transformations.quaternion_multiply(
                tf.transformations.quaternion_inverse(world_grasp_q),
                cube_quat))
        self._sim_cube_local_orientation /= np.linalg.norm(
            self._sim_cube_local_orientation)

        self.stop_sim_target_lock()
        if not self.set_sim_cube_gravity(False):
            return False
        self._sim_grasp_following = True
        self._sim_grasp_thread = threading.Thread(
            target=self._sim_grasp_follow_loop, daemon=True)
        self._sim_grasp_thread.start()
        rospy.logwarn(
            f'[Transport Grasp Assist] 几何检查通过(distance={distance:.3f}m)；'
            '已启用80Hz完整刚体位姿跟随。')
        return True

    # ------------------------------------------------------------------
    # Destination geometry and base motion
    # ------------------------------------------------------------------
    def get_destination_pose_base(self):
        """Return the chosen tabletop point in base_footprint coordinates."""
        try:
            rospy.wait_for_service('/gazebo/get_model_state', timeout=1.0)
            state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)(
                    self.destination_table,
                    'tiago_dual::base_footprint')
            if not state.success:
                rospy.logerr(
                    f'[Place Geometry] 无法读取目标桌 {self.destination_table}: '
                    f'{state.status_message}')
                return None

            q = state.pose.orientation
            rotation = tf.transformations.quaternion_matrix(
                [q.x, q.y, q.z, q.w])[:3, :3]
            local_target = np.asarray([
                self.destination_local_x,
                self.destination_local_y,
                self.table_model_top_offset + 0.5 * self.object_height])
            table_in_base = np.asarray([
                state.pose.position.x,
                state.pose.position.y,
                state.pose.position.z])
            target = table_in_base + rotation.dot(local_target)

            pose = PoseStamped()
            pose.header.frame_id = 'base_footprint'
            pose.header.stamp = rospy.Time(0)
            pose.pose.position.x = float(target[0])
            pose.pose.position.y = float(target[1])
            pose.pose.position.z = float(target[2])
            pose.pose.orientation.w = 1.0
            return pose
        except (rospy.ROSException, rospy.ServiceException) as exc:
            rospy.logerr(f'[Place Geometry] Gazebo 服务失败: {exc}')
            return None

    def _send_navigation_waypoint(self, client, x, y, yaw, label,
                                  timeout=65.0):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        q = tf.transformations.quaternion_from_euler(
            0.0, 0.0, yaw)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]
        rospy.loginfo(
            f'[Transport Navigation/{label}] 发送航点 '
            f'({x:.2f}, {y:.2f}, yaw={math.degrees(yaw):.0f}°)')
        client.send_goal(goal)
        if not client.wait_for_result(rospy.Duration(timeout)):
            client.cancel_goal()
            rospy.logerr(
                f'[Transport Navigation/{label}] {timeout:.0f}s 内未到达。')
            return False
        if client.get_state() != actionlib.GoalStatus.SUCCEEDED:
            rospy.logerr(
                f'[Transport Navigation/{label}] '
                f'move_base 状态={client.get_state()}。')
            return False
        rospy.loginfo(f'[Transport Navigation/{label}] 已到达。')
        return True

    def navigate_to_destination(self):
        client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        if not client.wait_for_server(rospy.Duration(10.0)):
            rospy.logerr('[Transport Navigation] move_base 不可用。')
            return False

        rospy.logwarn(
            '[Transport Navigation] 携物状态下从取物桌右侧绕行；'
            '方块将保持随夹爪约束。')
        waypoints = [
            (self.transport_via_x, self.transport_via_y_near,
             -0.5 * math.pi, '绕出取物桌'),
            (self.transport_via_x, self.transport_via_y_far,
             math.pi, '沿桌外侧南移'),
            (self.place_nav_x, self.place_nav_y,
             self.place_nav_yaw, '进入放置作业位')]
        for x, y, yaw, label in waypoints:
            if not self._send_navigation_waypoint(
                    client, x, y, yaw, label):
                return False
        rospy.loginfo('[Transport Navigation] 已到达第二张桌子的粗定位航点。')
        return True

    def fine_approach_destination(self):
        rate = rospy.Rate(10)
        deadline = rospy.Time.now() + rospy.Duration(22.0)
        success = False
        while rospy.Time.now() < deadline and not rospy.is_shutdown():
            target = self.get_destination_pose_base()
            if target is None:
                rate.sleep()
                continue
            x = target.pose.position.x
            y = target.pose.position.y
            rospy.loginfo(
                f'[Place Approach] 放置点基座坐标 x={x:.3f}, y={y:.3f}')
            if (abs(x - self.place_base_x) <= 0.015
                    and abs(y - self.place_base_y) <= 0.018):
                self.destination_pose_base = target
                success = True
                break

            twist = Twist()
            twist.linear.x = float(np.clip(
                0.35 * (x - self.place_base_x), -0.035, 0.055))
            twist.angular.z = float(np.clip(
                1.0 * (y - self.place_base_y), -0.14, 0.14))
            self.cmd_pub.publish(twist)
            rate.sleep()

        self.cmd_pub.publish(Twist())
        rospy.sleep(1.2)
        if success:
            self.destination_pose_base = (
                self.get_destination_pose_base()
                or self.destination_pose_base)
        return success

    # ------------------------------------------------------------------
    # Carry and placement motions
    # ------------------------------------------------------------------
    def move_to_carry_pose(self):
        current = self.current_grasp_frame_pose()
        if current is None:
            rospy.logerr('[Carry Pose] 无法读取当前夹爪位姿。')
            return False

        raised = copy.deepcopy(current)
        raised.pose.position.z = max(current.pose.position.z, self.carry_z)
        up_ok, up_fraction = self.cartesian_to(
            [raised], 'PAL Carry Raise', min_fraction=0.97,
            velocity=0.055, acceleration=0.04,
            goal_tolerance=0.16)
        if not up_ok:
            rospy.logerr(
                f'[Carry Pose] 上抬失败，fraction={up_fraction:.3f}')
            return False

        # Plan the short retraction from the newly measured joint state.  This
        # avoids a single Cartesian solution jumping between wrist branches at
        # the intermediate waypoint.
        live = self.current_grasp_frame_pose()
        if live is None:
            return False
        carry = copy.deepcopy(live)
        carry.pose.position.x = self.carry_x
        carry.pose.position.y = self.carry_y
        carry.pose.position.z = self.carry_z
        ok, fraction = self.cartesian_to(
            [carry], 'PAL Carry Retract', min_fraction=0.97,
            velocity=0.05, acceleration=0.04,
            goal_tolerance=0.16)
        rospy.loginfo(
            f'[Carry Pose] 上抬={up_fraction:.3f}, '
            f'收回={fraction:.3f}, 结果={ok}')
        return ok

    def back_away_before_stow(self):
        """Create physical clearance from the table before calling home_left."""
        rospy.logwarn(
            '[PAL Post-place Base Retreat] 左臂已在高位内收；'
            '底盘后退离开桌沿后再执行最终收臂。')
        rate = rospy.Rate(10)
        deadline = rospy.Time.now() + rospy.Duration(10.0)
        reached = False
        last_x = None
        while rospy.Time.now() < deadline and not rospy.is_shutdown():
            target = self.get_destination_pose_base()
            if target is None:
                rate.sleep()
                continue
            x = target.pose.position.x
            y = target.pose.position.y
            last_x = x
            rospy.loginfo(
                f'[PAL Post-place Base Retreat] '
                f'桌面放置点距离 x={x:.3f}m, 目标>='
                f'{self.post_place_stow_distance:.3f}m')
            if x >= self.post_place_stow_distance:
                reached = True
                break

            twist = Twist()
            # Negative base X moves away from the table.  Taper the speed near
            # the target so the final stop does not visibly rock the raised arm.
            remaining = self.post_place_stow_distance - x
            twist.linear.x = -float(np.clip(
                0.45 * remaining, 0.025, 0.060))
            twist.angular.z = float(np.clip(
                0.7 * (y - self.place_base_y), -0.08, 0.08))
            self.cmd_pub.publish(twist)
            rate.sleep()

        self.cmd_pub.publish(Twist())
        rospy.sleep(1.0)
        if reached:
            rospy.loginfo(
                '[PAL Post-place Base Retreat] 已退出桌沿机械臂扫掠区。')
        else:
            rospy.logerr(
                f'[PAL Post-place Base Retreat] 后退未完成，最后距离='
                f'{last_x if last_x is not None else float("nan"):.3f}m；'
                '禁止执行无约束 home_left。')
        return reached

    def place_on_destination(self):
        target = self.get_destination_pose_base()
        current = self.current_grasp_frame_pose()
        if target is None or current is None:
            return False
        self.destination_pose_base = target
        q = [current.pose.orientation.x, current.pose.orientation.y,
             current.pose.orientation.z, current.pose.orientation.w]

        # Move over the placement point while the full-height table shield is
        # active, then switch to the narrow rear shield for the final descent.
        self.add_table_to_scene(target, mode='hover')
        hover = self.make_grasp_frame_pose(
            target, q,
            target.pose.position.z + self.place_hover_clearance)
        ok, fraction = self.cartesian_to(
            [hover], 'PAL Place Hover', min_fraction=0.94,
            velocity=0.055, acceleration=0.04,
            goal_tolerance=0.16)
        if not ok:
            rospy.logerr(
                f'[PAL Place Hover] 路径失败，fraction={fraction:.3f}')
            return False

        target = self.get_destination_pose_base() or target
        self.add_table_to_scene(target, mode='grasp')
        release = self.make_grasp_frame_pose(
            target, q,
            target.pose.position.z + self.grasp_center_bias
            + self.release_clearance)
        ok, fraction = self.cartesian_to(
            [release], 'PAL Place Descent', min_fraction=0.94,
            velocity=0.035, acceleration=0.03,
            goal_tolerance=0.16)
        if not ok:
            rospy.logerr(
                f'[PAL Place Descent] 路径失败，fraction={fraction:.3f}')
            return False

        rospy.logwarn('[PAL Release] 已到达桌面上方，正在张开夹爪。')
        opened = self.command_parallel_gripper(
            self.gripper_open_joint, 'PAL Release', expect_open=True)

        # The cube is held stationary during finger opening, then the simulated
        # grasp constraint is removed and gravity settles it by only 8mm.
        self.stop_sim_grasp_assist(keep_suspended=False)
        self.sim_grasp_assisted = False
        rospy.sleep(1.2)
        placed = self.verify_placement(target)

        # Leave the object behind.  First retreat vertically, then retract the
        # gripper horizontally while it is still high.  The home_left preset is
        # only allowed after the mobile base has also backed clear of the table.
        retreat = copy.deepcopy(hover)
        retreat.pose.position.z += 0.04
        retreat_ok, _ = self.cartesian_to(
            [retreat], 'PAL Place Retreat', min_fraction=0.90,
            velocity=0.06, acceleration=0.05,
            goal_tolerance=0.18)
        retract_ok = False
        if retreat_ok:
            self.add_table_to_scene(target, mode='hover')
            live = self.current_grasp_frame_pose()
            if live is not None:
                safe_retract = copy.deepcopy(live)
                safe_retract.pose.position.x = self.carry_x
                safe_retract.pose.position.y = self.carry_y
                # Preserve the measured high retreat height; do not descend
                # while moving back over the front edge of the table.
                safe_retract.pose.position.z = max(
                    live.pose.position.z, retreat.pose.position.z)
                retract_ok, retract_fraction = self.cartesian_to(
                    [safe_retract], 'PAL Post-place High Retract',
                    min_fraction=0.94, velocity=0.05,
                    acceleration=0.04, goal_tolerance=0.18)
                rospy.loginfo(
                    f'[PAL Post-place High Retract] '
                    f'路径={retract_fraction:.3f}, 结果={retract_ok}')
        base_clear = self.back_away_before_stow() if retract_ok else False
        # The collision object was inserted in base_footprint coordinates for
        # stationary manipulation.  Remove it only after the real table is far
        # outside the arm sweep and immediately before the preset motion.
        self.scene.remove_world_object('table')
        home_ok = self.play_motion_goal('home_left') if base_clear else False
        if not home_ok:
            rospy.logwarn(
                '[PAL Post-place] home_left 未确认成功；物块已安全释放，'
                '机械臂保持在桌面上方内收姿态。')
        return bool(opened and placed and retreat_ok and retract_ok
                    and base_clear and home_ok)

    def verify_placement(self, expected_base):
        actual = self.get_sim_object_pose_base()
        if actual is None:
            rospy.logerr('[Place Verification] 无法读取放置后的方块位置。')
            return False
        dx = actual.pose.position.x - expected_base.pose.position.x
        dy = actual.pose.position.y - expected_base.pose.position.y
        dz = actual.pose.position.z - expected_base.pose.position.z
        planar = math.hypot(dx, dy)
        rospy.loginfo(
            f'[Place Verification] 平面误差={planar:.3f}m, '
            f'高度误差={dz:+.3f}m, 当前z={actual.pose.position.z:.3f}m')
        return planar <= 0.075 and abs(dz) <= 0.055

    # ------------------------------------------------------------------
    # Top-level sequence
    # ------------------------------------------------------------------
    def run_transport_task(self):
        # Run the known-good visual navigation and grasp pipeline first.
        super().run_state_machine()
        if self.state != 'SUCCESS':
            rospy.logerr('[Transport Task] 前置抓取未成功，停止搬运。')
            return False

        rospy.logwarn('[Transport Task] 抓取阶段成功，进入跨桌搬运阶段。')
        if not self.start_sim_grasp_assist():
            rospy.logerr('[Transport Task] 无法恢复方块随夹爪约束。')
            return False
        self.sim_grasp_assisted = True

        success = False
        try:
            if not self.move_to_carry_pose():
                rospy.logerr('[Transport Task] 无法收回到携物姿态。')
                return False
            if not self.navigate_to_destination():
                return False
            if not self.fine_approach_destination():
                rospy.logerr('[Transport Task] 第二张桌子底盘精调失败。')
                return False
            if not self.place_on_destination():
                rospy.logerr('[Transport Task] 放置或放置验证失败。')
                return False
            success = True
            rospy.logwarn(
                '[Transport Task] 自主抓取、跨桌运输与放置全部成功！')
            return True
        finally:
            self.cmd_pub.publish(Twist())
            if not success and self.sim_grasp_assisted:
                self.stop_sim_grasp_assist(keep_suspended=False)
                self.sim_grasp_assisted = False
            self.scene.remove_world_object('table')


if __name__ == '__main__':
    demo = None
    try:
        demo = TiagoGripperTransporter()
        rospy.sleep(2.0)
        demo.run_transport_task()
    except Exception as exc:
        rospy.logerr(f'[Transport Fatal] 未捕获异常: {exc}')
        if demo is not None:
            try:
                demo.cmd_pub.publish(Twist())
                demo.stop_sim_target_lock()
                if demo.sim_grasp_assisted:
                    demo.stop_sim_grasp_assist(keep_suspended=False)
                demo.set_sim_cube_gravity(True)
            except Exception as cleanup_exc:
                rospy.logerr(f'[Transport Fatal] 清理失败: {cleanup_exc}')
    finally:
        moveit_commander.roscpp_shutdown()
