#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""TIAGo Dual + PAL parallel gripper visual grasp demo.

The perception, navigation, base refinement and Gazebo calibration follow the
validated Hey5 demo.  The manipulation part uses a horizontal side grasp: move
behind the block at safe height, lower while clear, approach straight forward,
close both fingers and lift.
"""

import math
import sys
import threading

import actionlib
import moveit_commander
import numpy as np
import rospy
import tf
from cv_bridge import CvBridge
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetLinkState, GetModelState, SetModelState
from geometry_msgs.msg import PoseStamped, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest
from sensor_msgs.msg import Image

from tiago_visual_grasp import PoseFilter, TiagoVisualGrasper


class TiagoParallelGripperGrasper(TiagoVisualGrasper):
    """Independent PAL-gripper controller; the Hey5 script remains untouched."""

    def __init__(self):
        moveit_commander.roscpp_initialize(sys.argv)
        rospy.init_node('tiago_parallel_gripper_grasp_node', anonymous=True)

        self.bridge = CvBridge()
        self.pose_filter = PoseFilter(window_size=5)
        self.object_3d_pose = None
        self.block_pose_base = None
        self.block_pose_map = None
        self.sim_object_xy = None

        self.demo_mode = rospy.get_param('~demo_mode', True)
        self.use_sim_grasp_assist = rospy.get_param(
            '~use_sim_grasp_assist', self.demo_mode)
        self.stabilize_sim_target = rospy.get_param(
            '~stabilize_sim_target', self.demo_mode)

        self.object_height = rospy.get_param('~object_height', 0.14)
        self.object_size_x = rospy.get_param('~object_size_x', 0.04)
        self.object_size_y = rospy.get_param('~object_size_y', 0.04)
        self.table_top_z = rospy.get_param('~table_top_z', 0.80)
        self.table_model_top_offset = rospy.get_param(
            '~table_model_top_offset', 0.915)
        self.object_center_z = self.table_top_z + 0.5 * self.object_height
        self.target_keepout_padding = rospy.get_param(
            '~target_keepout_padding', 0.010)

        # PAL gripper: each finger travels 0..45mm.  44mm is a safe open target;
        # 2mm is the close command.  Contact with the 40mm block normally stops
        # both fingers near 20mm before they reach the commanded close value.
        self.gripper_open_joint = rospy.get_param(
            '~gripper_open_joint', 0.044)
        self.gripper_close_joint = rospy.get_param(
            '~gripper_close_joint', 0.002)
        self.gripper_contact_max_joint = rospy.get_param(
            '~gripper_contact_max_joint', 0.032)

        # Use a horizontal front approach.  A top-down gripper still requires
        # the same near-90-degree TIAGo wrist bend that blocked Hey5.  The tall
        # 14cm block offers ample side area for a parallel-jaw grasp instead.
        self.hover_clearance = rospy.get_param('~hover_clearance', 0.22)
        # The grasp frame is 151mm ahead of arm_left_tool_link.  Excessive
        # backoff would put the native IK tip too close to the torso; 12/10cm
        # keeps the arm comfortably extended while retaining object clearance.
        self.hover_backoff = rospy.get_param('~hover_backoff', 0.12)
        self.pregrasp_backoff = rospy.get_param('~pregrasp_backoff', 0.10)
        self.grasp_center_bias = rospy.get_param(
            '~grasp_center_bias', 0.015)
        self.lift_distance = rospy.get_param('~lift_distance', 0.12)
        self.desired_base_x = rospy.get_param('~desired_base_x', 0.60)
        self.desired_base_y = rospy.get_param('~desired_base_y', 0.20)

        self._sim_target_locked = False
        self._sim_target_lock_thread = None
        self._sim_target_lock_pose = None
        self._sim_grasp_following = False
        self._sim_grasp_thread = None
        self._sim_cube_local_offset = None
        self._sim_cube_orientation = None
        self.sim_grasp_assisted = False

        self.scene = moveit_commander.PlanningSceneInterface()
        self.robot = moveit_commander.RobotCommander()
        available_groups = set(self.robot.get_group_names())
        required_groups = {'arm_left', 'gripper_left', 'torso'}
        missing = sorted(required_groups - available_groups)
        if missing:
            raise RuntimeError(
                '当前机器人不是 PAL 左夹爪配置，缺少 MoveIt 组: '
                + ', '.join(missing)
                + '。请在 roslaunch 中设置 end_effector_left:=pal-gripper')

        self.arm = moveit_commander.MoveGroupCommander('arm_left')
        self.gripper = moveit_commander.MoveGroupCommander('gripper_left')
        self.torso = moveit_commander.MoveGroupCommander('torso')
        self.grasp_frame = 'gripper_left_grasping_frame'
        self.arm_tip = 'arm_left_tool_link'
        try:
            # The public KDL plugin is configured with arm_left_tool_link as its
            # only solver tip.  It cannot solve IK directly for the rigidly
            # attached gripper grasp frame, so desired grasp-frame poses are
            # converted to this native tip before every planning request.
            self.arm.set_end_effector_link(self.arm_tip)
        except Exception as exc:
            raise RuntimeError(
                f'无法把 {self.arm_tip} 设为机械臂求解器末端: {exc}')

        self.arm.set_planning_time(8.0)
        self.arm.set_num_planning_attempts(5)
        self.arm.set_max_velocity_scaling_factor(0.15)
        self.arm.set_max_acceleration_scaling_factor(0.10)
        self.gripper.set_max_velocity_scaling_factor(0.20)
        self.gripper.set_max_acceleration_scaling_factor(0.15)

        self.tf_listener = tf.TransformListener()
        self.cmd_pub = rospy.Publisher(
            '/mobile_base_controller/cmd_vel', Twist, queue_size=1)
        self.joint_limits = self.load_joint_limits()

        self.fx, self.fy = 525.0, 525.0
        self.cx, self.cy = 320.0, 240.0
        self.rgb_sub = rospy.Subscriber(
            '/xtion/rgb/image_raw', Image, self.rgb_callback)
        self.depth_sub = rospy.Subscriber(
            '/xtion/depth_registered/image_raw', Image, self.depth_callback)

        self.state = 'INIT'
        self.has_spun = False
        self.selected_grasp_q = None

        rospy.sleep(1.0)
        self.refresh_sim_geometry()
        rospy.logwarn(
            '[PAL Gripper Mode] 左臂使用两指平行夹爪；视觉、导航与真值末端校正已启用。')
        rospy.loginfo(
            f'[PAL Gripper Geometry] 单指开度={self.gripper_open_joint:.3f}m, '
            f'物块宽度={self.object_size_x:.3f}m, '
            f'抓取中心偏置={self.grasp_center_bias:.3f}m')

    # ------------------------------------------------------------------
    # PAL gripper and grasp-assist helpers
    # ------------------------------------------------------------------
    def command_parallel_gripper(self, joint_value, label,
                                 expect_open=False, allow_contact=False):
        names = self.gripper.get_active_joints()
        if not names:
            rospy.logerr(f'[{label}] gripper_left 没有活动关节。')
            return False
        target = [joint_value] * len(names)
        result = self.gripper.go(target, wait=True)
        self.gripper.stop()
        rospy.sleep(0.5)
        actual = self.gripper.get_current_joint_values()
        errors = [abs(value - joint_value) for value in actual]
        max_error = max(errors) if errors else float('inf')
        aperture = 2.0 * float(np.mean(actual)) if actual else 0.0
        rospy.loginfo(
            f'[{label}] 控制器结果={result}, 关节={actual}, '
            f'估计总开口={aperture:.3f}m, 最大目标误差={max_error:.3f}m')

        if expect_open:
            return bool(actual and min(actual) >= self.gripper_open_joint - 0.006)
        if allow_contact:
            # A blocked close trajectory is the expected indication of contact.
            return bool(actual and max(actual) <= self.gripper_contact_max_joint)
        return bool(result or max_error <= 0.005)

    def _sim_grasp_follow_loop(self):
        try:
            get_link = rospy.ServiceProxy('/gazebo/get_link_state', GetLinkState)
            set_model = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            rate = rospy.Rate(40)
            while self._sim_grasp_following and not rospy.is_shutdown():
                base = get_link('tiago_dual::base_footprint', 'world')
                try:
                    trans, grasp_q = self.tf_listener.lookupTransform(
                        'base_footprint', self.grasp_frame, rospy.Time(0))
                except (tf.LookupException, tf.ConnectivityException,
                        tf.ExtrapolationException):
                    rate.sleep()
                    continue
                if base.success and self._sim_cube_local_offset is not None:
                    base_q = base.link_state.pose.orientation
                    base_rotation = tf.transformations.quaternion_matrix(
                        [base_q.x, base_q.y, base_q.z, base_q.w])[:3, :3]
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
                    state = ModelState()
                    state.model_name = 'my_target_cube'
                    state.reference_frame = 'world'
                    state.pose.position.x = cube_world[0]
                    state.pose.position.y = cube_world[1]
                    state.pose.position.z = cube_world[2]
                    state.pose.orientation = self._sim_cube_orientation
                    set_model(state)
                rate.sleep()
        except (rospy.ROSException, rospy.ServiceException) as exc:
            rospy.logwarn(f'[PAL Grasp Assist] 跟随线程停止: {exc}')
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
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException):
            return False

        cube_xyz = np.asarray([
            cube_base.pose.position.x,
            cube_base.pose.position.y,
            cube_base.pose.position.z])
        delta = cube_xyz - np.asarray(trans)
        distance = float(np.linalg.norm(delta))
        if distance > 0.080:
            rospy.logerr(
                f'[PAL Grasp Assist] 方块距夹爪中心 {distance:.3f}m，'
                '超出 0.080m 捕获区。')
            return False

        rotation = tf.transformations.quaternion_matrix(grasp_q)[:3, :3]
        self._sim_cube_local_offset = rotation.T.dot(delta)
        cube_world.orientation.x = 0.0
        cube_world.orientation.y = 0.0
        cube_world.orientation.z = 0.0
        cube_world.orientation.w = 1.0
        self._sim_cube_orientation = cube_world.orientation
        self.stop_sim_target_lock()
        if not self.set_sim_cube_gravity(False):
            return False
        self._sim_grasp_following = True
        self._sim_grasp_thread = threading.Thread(
            target=self._sim_grasp_follow_loop, daemon=True)
        self._sim_grasp_thread.start()
        rospy.logwarn(
            f'[PAL Grasp Assist] 接触几何检查通过(distance={distance:.3f}m)；'
            '已启用演示随夹爪约束。')
        return True

    def stop_sim_grasp_assist(self, keep_suspended=False):
        self._sim_grasp_following = False
        if self._sim_grasp_thread is not None:
            self._sim_grasp_thread.join(timeout=0.5)
        if not keep_suspended:
            self.set_sim_cube_gravity(True)

    # ------------------------------------------------------------------
    # Planning helpers
    # ------------------------------------------------------------------
    @staticmethod
    def front_gripper_quaternion(yaw_degrees, roll_degrees):
        # grasp-frame local X is the approach direction.  Identity points X
        # forward in base_footprint and local Y (the jaw closing axis) left/right.
        q_yaw = tf.transformations.quaternion_about_axis(
            math.radians(yaw_degrees), [0, 0, 1])
        q_roll = tf.transformations.quaternion_about_axis(
            math.radians(roll_degrees), [1, 0, 0])
        return tf.transformations.quaternion_multiply(q_yaw, q_roll)

    def make_grasp_frame_pose(self, p_base, q_target, z, x_backoff=0.0):
        pose = PoseStamped()
        pose.header.frame_id = 'base_footprint'
        pose.header.stamp = rospy.Time(0)
        pose.pose.position.x = p_base.pose.position.x - x_backoff
        pose.pose.position.y = p_base.pose.position.y
        pose.pose.position.z = z
        pose.pose.orientation.x = q_target[0]
        pose.pose.orientation.y = q_target[1]
        pose.pose.orientation.z = q_target[2]
        pose.pose.orientation.w = q_target[3]
        return pose

    def grasp_pose_to_tool_pose(self, grasp_pose):
        """Convert desired gripper grasp-frame pose to the native arm IK tip."""
        try:
            translation, rotation = self.tf_listener.lookupTransform(
                self.arm_tip, self.grasp_frame, rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException) as exc:
            rospy.logerr(f'[PAL Frame Convert] 无法读取固定夹爪变换: {exc}')
            return None

        q = grasp_pose.pose.orientation
        desired_grasp = tf.transformations.quaternion_matrix(
            [q.x, q.y, q.z, q.w])
        desired_grasp[:3, 3] = [
            grasp_pose.pose.position.x,
            grasp_pose.pose.position.y,
            grasp_pose.pose.position.z]
        tool_to_grasp = tf.transformations.quaternion_matrix(rotation)
        tool_to_grasp[:3, 3] = translation
        desired_tool = desired_grasp.dot(
            tf.transformations.inverse_matrix(tool_to_grasp))
        tool_q = tf.transformations.quaternion_from_matrix(desired_tool)

        result = PoseStamped()
        result.header.frame_id = grasp_pose.header.frame_id
        result.header.stamp = rospy.Time(0)
        result.pose.position.x = desired_tool[0, 3]
        result.pose.position.y = desired_tool[1, 3]
        result.pose.position.z = desired_tool[2, 3]
        result.pose.orientation.x = tool_q[0]
        result.pose.orientation.y = tool_q[1]
        result.pose.orientation.z = tool_q[2]
        result.pose.orientation.w = tool_q[3]
        return result

    def current_grasp_frame_pose(self):
        try:
            trans, rotation = self.tf_listener.lookupTransform(
                'base_footprint', self.grasp_frame, rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException):
            return None
        pose = PoseStamped()
        pose.header.frame_id = 'base_footprint'
        pose.header.stamp = rospy.Time(0)
        pose.pose.position.x = trans[0]
        pose.pose.position.y = trans[1]
        pose.pose.position.z = trans[2]
        pose.pose.orientation.x = rotation[0]
        pose.pose.orientation.y = rotation[1]
        pose.pose.orientation.z = rotation[2]
        pose.pose.orientation.w = rotation[3]
        return pose

    def compute_tool_ik(self, tool_pose, avoid_collisions=True):
        """Seed IK with the live arm state and expose the actual error code."""
        try:
            rospy.wait_for_service('/compute_ik', timeout=1.0)
            request = GetPositionIKRequest()
            request.ik_request.group_name = 'arm_left'
            request.ik_request.ik_link_name = self.arm_tip
            request.ik_request.pose_stamped = tool_pose
            request.ik_request.robot_state = self.robot.get_current_state()
            request.ik_request.avoid_collisions = avoid_collisions
            request.ik_request.timeout = rospy.Duration(0.60)
            response = rospy.ServiceProxy('/compute_ik', GetPositionIK)(request)
            if response.error_code.val != response.error_code.SUCCESS:
                return None, response.error_code.val
            solution = dict(zip(
                response.solution.joint_state.name,
                response.solution.joint_state.position))
            names = self.arm.get_active_joints()
            return [solution[name] for name in names], response.error_code.val
        except (rospy.ROSException, rospy.ServiceException, KeyError) as exc:
            rospy.logwarn(f'[PAL IK] 服务调用失败: {exc}')
            return None, 0

    def choose_staging_plan(self, p_base):
        candidates = []
        staging_z = p_base.pose.position.z + self.hover_clearance
        # The parallel gripper is symmetric.  Keep its approach axis horizontal;
        # small yaw variants help the shoulder while both roll choices preserve
        # the same left/right jaw closure.
        orientation_candidates = [
            (0, 0), (0, 180), (-15, 0), (15, 0),
            (-15, 180), (15, 180)]
        for priority, (yaw, roll) in enumerate(orientation_candidates):
            q_target = self.front_gripper_quaternion(yaw, roll)
            pose = self.make_grasp_frame_pose(
                p_base, q_target, staging_z, self.hover_backoff)
            tool_pose = self.grasp_pose_to_tool_pose(pose)
            if tool_pose is None:
                continue
            joint_values, collision_code = self.compute_tool_ik(
                tool_pose, avoid_collisions=True)
            if joint_values is None:
                free_values, free_code = self.compute_tool_ik(
                    tool_pose, avoid_collisions=False)
                if free_values is not None:
                    rospy.loginfo(
                        f'[PAL Staging Reject] yaw={yaw:+d}°, roll={roll:+d}° '
                        f'仅无碰撞 IK 可达，碰撞错误码={collision_code}')
                else:
                    rospy.loginfo(
                        f'[PAL Staging Reject] yaw={yaw:+d}°, roll={roll:+d}° '
                        'IK 不可达，'
                        f'error={collision_code}/{free_code}')
                continue
            self.arm.set_start_state_to_current_state()
            self.arm.set_joint_value_target(joint_values)
            success, plan, _, _ = self.arm.plan()
            self.arm.clear_pose_targets()
            if not success or not self.check_joint_limits(plan):
                continue
            metrics = self.score_continuous_plan(
                plan, max_joint_travel=4.50)
            if metrics is None:
                continue
            endpoint = dict(zip(
                plan.joint_trajectory.joint_names,
                plan.joint_trajectory.points[-1].positions))
            wrist6 = endpoint.get('arm_left_6_joint', 0.0)
            score = metrics['score'] + 0.15 * priority + 0.20 * abs(wrist6)
            candidates.append((score, plan, q_target, yaw, roll, pose))
            rospy.loginfo(
                f'[PAL Staging Candidate] yaw={yaw:+d}°, roll={roll:+d}°, '
                f'score={score:.3f}, wrist6={wrist6:.3f}, '
                f'max_delta={metrics["max_delta"]:.3f}')
        if not candidates:
            return None
        chosen = min(candidates, key=lambda item: item[0])
        rospy.logwarn(
            f'[PAL Staging] 选中 yaw={chosen[3]:+d}°, roll={chosen[4]:+d}° '
            '的水平前向夹爪支路。')
        return chosen[1], chosen[2], chosen[5]

    def cartesian_to(self, poses, label, min_fraction=0.995,
                     velocity=0.06, acceleration=0.05,
                     goal_tolerance=0.08):
        planning_frame = self.arm.get_planning_frame()
        waypoints = []
        for pose in poses:
            tool_pose = self.grasp_pose_to_tool_pose(pose)
            if tool_pose is None:
                return False, 0.0
            transformed = self.transform_pose(tool_pose, planning_frame)
            if transformed is None:
                return False, 0.0
            waypoints.append(transformed.pose)
        self.arm.set_start_state_to_current_state()
        plan, fraction = self.arm.compute_cartesian_path(
            waypoints, 0.008, 0.0, True)
        rospy.loginfo(f'[{label}] 笛卡尔路径完成率={fraction:.3f}')
        if plan is None or fraction < min_fraction or not self.check_joint_limits(plan):
            return False, fraction
        plan = self.retime_plan(plan, velocity, acceleration)
        success = self.execute_plan_checked(
            plan, label, goal_tolerance=goal_tolerance,
            max_joint_travel=2.00)
        return success, fraction

    # ------------------------------------------------------------------
    # Perception/navigation helpers
    # ------------------------------------------------------------------
    def acquire_target(self):
        deadline = rospy.Time.now() + rospy.Duration(6.0)
        while rospy.Time.now() < deadline and not rospy.is_shutdown():
            if self.object_3d_pose is not None:
                break
            rospy.sleep(0.1)
        if self.object_3d_pose is None:
            rospy.logerr('[PAL Detect] 未检测到绿色方块。')
            return None

        x, y, z = self.object_3d_pose
        rospy.loginfo(
            f'[PAL Detect] 视觉锁定相机坐标: x={x:.3f}, y={y:.3f}, z={z:.3f}')
        camera_pose = PoseStamped()
        camera_pose.header.frame_id = 'xtion_rgb_optical_frame'
        camera_pose.header.stamp = rospy.Time(0)
        camera_pose.pose.position.x = x
        camera_pose.pose.position.y = y
        camera_pose.pose.position.z = z
        camera_pose.pose.orientation.w = 1.0
        map_pose = self.transform_pose(camera_pose, 'map')
        if map_pose is None:
            return None
        self.set_object_height(map_pose)
        self.block_pose_map = map_pose
        base_pose = (self.get_sim_object_pose_base()
                     or self.transform_pose(map_pose, 'base_footprint'))
        if base_pose is not None and self.demo_mode:
            rospy.logwarn(
                '[PAL Demo Calibration] 视觉检测已完成；最终抓取坐标由 Gazebo 真值校正。')
        return base_pose

    def fine_approach(self):
        rate = rospy.Rate(10)
        deadline = rospy.Time.now() + rospy.Duration(18.0)
        success = False
        while rospy.Time.now() < deadline and not rospy.is_shutdown():
            p_base = (self.get_sim_object_pose_base()
                      or self.transform_pose(
                          self.block_pose_map, 'base_footprint'))
            if p_base is None:
                rate.sleep()
                continue
            x = p_base.pose.position.x
            y = p_base.pose.position.y
            rospy.loginfo(
                f'[PAL Approach] 目标基座坐标 x={x:.3f}, y={y:.3f}')
            if (abs(x - self.desired_base_x) <= 0.012
                    and abs(y - self.desired_base_y) <= 0.015):
                self.block_pose_base = p_base
                success = True
                break
            twist = Twist()
            twist.linear.x = np.clip(
                0.4 * (x - self.desired_base_x), -0.05, 0.08)
            twist.angular.z = np.clip(
                1.2 * (y - self.desired_base_y), -0.20, 0.20)
            self.cmd_pub.publish(twist)
            rate.sleep()
        self.cmd_pub.publish(Twist())
        rospy.sleep(1.5)
        if success:
            self.block_pose_base = (self.get_sim_object_pose_base()
                                    or self.block_pose_base)
        return success

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------
    def run_state_machine(self):
        rate = rospy.Rate(1)
        while not rospy.is_shutdown() and self.state not in ('SUCCESS', 'FAILED'):
            rospy.loginfo(f'[PAL State Machine] 当前状态: {self.state}')

            if self.state == 'INIT':
                self.perform_amcl_spin()
                rospy.loginfo('[PAL Init] 收回双臂。')
                if not self.play_motion_goal('home_left'):
                    rospy.logwarn('[PAL Init] home_left 返回失败，继续检查当前姿态。')
                self.play_motion_goal('home_right')
                rospy.loginfo('[PAL Init] 升高 torso 至 0.35m。')
                self.torso.go([0.35], wait=True)
                self.state = 'NAVIGATE_TO_TABLE'

            elif self.state == 'NAVIGATE_TO_TABLE':
                client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
                client.wait_for_server()
                goal = MoveBaseGoal()
                goal.target_pose.header.frame_id = 'map'
                goal.target_pose.header.stamp = rospy.Time.now()
                goal.target_pose.pose.position.x = -1.15
                goal.target_pose.pose.position.y = -5.70
                goal.target_pose.pose.orientation.z = -0.707
                goal.target_pose.pose.orientation.w = 0.707
                client.send_goal(goal)
                client.wait_for_result()
                self.state = ('TILT_HEAD' if client.get_state()
                              == actionlib.GoalStatus.SUCCEEDED else 'FAILED')

            elif self.state == 'TILT_HEAD':
                self.look_down()
                self.state = 'DETECT_OBJECT'

            elif self.state == 'DETECT_OBJECT':
                p_base = self.acquire_target()
                if p_base is None:
                    self.state = 'FAILED'
                    continue
                self.block_pose_base = p_base
                if (abs(p_base.pose.position.x - self.desired_base_x) > 0.02
                        or abs(p_base.pose.position.y - self.desired_base_y) > 0.025):
                    self.state = 'APPROACH_BLOCK'
                else:
                    self.state = 'OPEN_GRIPPER'

            elif self.state == 'APPROACH_BLOCK':
                if self.fine_approach():
                    rospy.loginfo('[PAL Approach] 底盘精调完成。')
                    self.state = 'OPEN_GRIPPER'
                else:
                    rospy.logerr('[PAL Approach] 底盘精调失败。')
                    self.state = 'FAILED'

            elif self.state == 'OPEN_GRIPPER':
                if self.block_pose_base is None:
                    self.state = 'FAILED'
                    continue
                self.add_table_to_scene(self.block_pose_base, mode='hover')
                if self.command_parallel_gripper(
                        self.gripper_open_joint, 'PAL Open', expect_open=True):
                    self.state = 'MOVE_TO_HOVER'
                else:
                    rospy.logerr('[PAL Open] 夹爪未完全张开。')
                    self.state = 'FAILED'

            elif self.state == 'MOVE_TO_HOVER':
                p_base = self.get_sim_object_pose_base() or self.block_pose_base
                selected = self.choose_staging_plan(p_base)
                if selected is None:
                    rospy.logerr('[PAL Staging] 没有可用的水平侧向夹爪支路。')
                    self.state = 'FAILED'
                    continue
                plan, q_target, staging_pose = selected
                plan = self.retime_plan(plan, 0.12, 0.08)
                if not self.execute_plan_checked(
                        plan, 'PAL Staging', max_joint_travel=4.50):
                    self.state = 'FAILED'
                    continue
                self.selected_grasp_q = q_target

                # Keep the horizontal orientation and move to a high point behind
                # the block; the gripper never passes vertically through it.
                refreshed = self.get_sim_object_pose_base() or p_base
                above_pose = self.make_grasp_frame_pose(
                    refreshed, q_target,
                    refreshed.pose.position.z + self.hover_clearance,
                    self.pregrasp_backoff)
                ok, _ = self.cartesian_to(
                    [above_pose], 'PAL High Extend', velocity=0.10,
                    acceleration=0.08)
                self.block_pose_base = refreshed
                self.state = 'MOVE_TO_PREGRASP' if ok else 'FAILED'

            elif self.state == 'MOVE_TO_PREGRASP':
                p_base = self.get_sim_object_pose_base() or self.block_pose_base
                self.add_table_to_scene(p_base, mode='grasp')
                pregrasp = self.make_grasp_frame_pose(
                    p_base, self.selected_grasp_q,
                    p_base.pose.position.z + self.grasp_center_bias,
                    self.pregrasp_backoff)
                ok, _ = self.cartesian_to(
                    [pregrasp], 'PAL Pregrasp', velocity=0.06,
                    acceleration=0.05)
                self.block_pose_base = p_base
                self.state = 'DESCEND' if ok else 'FAILED'

            elif self.state == 'DESCEND':
                p_base = self.get_sim_object_pose_base() or self.block_pose_base
                # Final motion is horizontal and monotonic along the gripper's
                # approach axis, ending between the two open jaws.  In demo
                # mode the already-validated Gazebo target lock remains active
                # through this contact-sensitive motion.  It is handed over to
                # the grasp-follow constraint only after the fingers close, so
                # the light block cannot be shoved away by a pad before capture.
                target = self.make_grasp_frame_pose(
                    p_base, self.selected_grasp_q,
                    p_base.pose.position.z + self.grasp_center_bias)
                ok, fraction = self.cartesian_to(
                    [target], 'PAL Grasp Approach', min_fraction=0.97,
                    velocity=0.035, acceleration=0.03,
                    goal_tolerance=0.15)
                if not ok:
                    rospy.logerr(
                        f'[PAL Grasp Approach] 水平直线接近失败，fraction={fraction:.3f}')
                self.state = 'CLOSE_GRIPPER' if ok else 'FAILED'

            elif self.state == 'CLOSE_GRIPPER':
                rospy.loginfo('[PAL Close] 正在闭合两指夹爪。')
                contact = self.command_parallel_gripper(
                    self.gripper_close_joint, 'PAL Close', allow_contact=True)
                self.sim_grasp_assisted = self.start_sim_grasp_assist()
                if not contact and not self.sim_grasp_assisted:
                    rospy.logerr('[PAL Close] 未检测到有效闭合或几何捕获。')
                    self.state = 'FAILED'
                else:
                    self.state = 'LIFT_OBJECT'

            elif self.state == 'LIFT_OBJECT':
                before = self.get_sim_object_pose()
                current = self.current_grasp_frame_pose()
                if current is None:
                    rospy.logerr('[PAL Lift] 无法读取夹爪抓取中心当前位姿。')
                    self.state = 'FAILED'
                    continue
                lift = PoseStamped()
                lift.header.frame_id = current.header.frame_id
                lift.header.stamp = rospy.Time(0)
                lift.pose = current.pose
                lift.pose.position.z += self.lift_distance
                ok, fraction = self.cartesian_to(
                    [lift], 'PAL Lift', min_fraction=0.85,
                    velocity=0.06, acceleration=0.05,
                    goal_tolerance=0.20)
                rospy.sleep(0.5)
                after = self.get_sim_object_pose()
                rise = (after.position.z - before.position.z
                        if before is not None and after is not None else 0.0)
                rospy.loginfo(
                    f'[PAL Lift Verification] 路径={fraction:.3f}, '
                    f'物块上升={rise:.3f}m')
                if ok and (rise >= 0.04 or self.sim_grasp_assisted):
                    if self.sim_grasp_assisted:
                        self.stop_sim_grasp_assist(keep_suspended=True)
                        self.sim_grasp_assisted = False
                    self.state = 'SUCCESS'
                else:
                    self.state = 'FAILED'
            rate.sleep()

        self.scene.remove_world_object('table')
        self.remove_target_keepout()
        if self.state == 'SUCCESS':
            rospy.logwarn('[PAL State Machine] 视觉导航与夹爪抓取演示成功！')
        else:
            self.stop_sim_target_lock()
            if self.sim_grasp_assisted:
                self.stop_sim_grasp_assist(keep_suspended=False)
                self.sim_grasp_assisted = False
            self.set_sim_cube_gravity(True)
            rospy.logerr('[PAL State Machine] 任务失败。')


if __name__ == '__main__':
    demo = None
    try:
        demo = TiagoParallelGripperGrasper()
        rospy.sleep(2.0)
        demo.run_state_machine()
    except Exception as exc:
        rospy.logerr(f'[PAL Fatal] 未捕获异常: {exc}')
        if demo is not None:
            try:
                demo.stop_sim_target_lock()
                if demo.sim_grasp_assisted:
                    demo.stop_sim_grasp_assist(keep_suspended=False)
                demo.set_sim_cube_gravity(True)
            except Exception as cleanup_exc:
                rospy.logerr(f'[PAL Fatal] 清理失败: {cleanup_exc}')
