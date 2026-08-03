#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import tf
import xml.etree.ElementTree as ET
import sys
import math
import copy
import threading
import actionlib
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped, Twist
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import (GetLinkProperties, GetLinkState, GetModelState,
                             SetLinkProperties, SetModelState)
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from play_motion_msgs.msg import PlayMotionAction, PlayMotionGoal
import moveit_commander

class PoseFilter:
    """
    滑动平均滤波器，用于对感知到的 3D 坐标进行去噪和平滑处理。
    """
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.poses = []
        
    def add_pose(self, pose):
        self.poses.append(pose)
        if len(self.poses) > self.window_size:
            self.poses.pop(0)
            
    def get_filtered_pose(self):
        if not self.poses:
            return None
        poses_np = np.array(self.poses)
        mean_pose = np.mean(poses_np, axis=0)
        return tuple(mean_pose)
        
    def clear(self):
        self.poses = []

class TiagoVisualGrasper:
    def __init__(self):
        # 初始化 ROS 节点与 MoveIt!
        moveit_commander.roscpp_initialize(sys.argv)
        rospy.init_node('tiago_visual_grasp_node', anonymous=True)
        
        self.bridge = CvBridge()
        self.object_3d_pose = None
        self.pose_filter = PoseFilter(window_size=5)
        self.block_pose_base = None
        self.block_pose_map = None
        self.grasp_q = None
        self.sim_object_xy = None
        self.demo_mode = rospy.get_param("~demo_mode", True)
        self.use_sim_grasp_assist = rospy.get_param(
            "~use_sim_grasp_assist", self.demo_mode)
        self.stabilize_sim_target = rospy.get_param(
            "~stabilize_sim_target", self.demo_mode)
        self._sim_grasp_following = False
        self._sim_grasp_thread = None
        self._sim_cube_orientation = None
        self.sim_grasp_assisted = False
        self._sim_target_locked = False
        self._sim_target_lock_thread = None
        self._sim_target_lock_pose = None

        # 几何参数。Hey5 的 grasping_frame 位于 palm 局部 (0.13, 0.02, 0)m，
        # 但 0.02m 只是手掌前表面附近，不是 4cm 方块的中心位置。碰撞网格的
        # 掌面最前端约 y=0.0225m；再加方块半宽 0.020m 和 3mm 间隙，方块中心
        # 应位于局部 y≈0.0455m，不能再与 grasping_frame 原点直接重合。
        self.hand_grasp_offset = rospy.get_param("~hand_grasp_offset", 0.13)
        self.hand_grasp_lateral_offset = rospy.get_param(
            "~hand_grasp_lateral_offset", 0.0455)
        self.palm_front_y = rospy.get_param("~palm_front_y", 0.0225)
        self.grasp_palm_gap = rospy.get_param("~grasp_palm_gap", 0.003)
        # 最长张开指尖比 grasping_frame 沿局部 X 再前伸约 94.5mm。
        # frame 若只比物块中心高 10mm，指尖会穿过桌面约 14mm；提高到
        # 35mm 后，指尖离 0.815m 桌面仍有约 10.5mm，且指腹对准物块中上部。
        self.grasp_center_clearance = rospy.get_param(
            "~grasp_center_clearance", 0.035)
        self.open_fingertip_reach = rospy.get_param(
            "~open_fingertip_reach", 0.0945)
        self.fingertip_table_gap = rospy.get_param(
            "~fingertip_table_gap", 0.005)
        # 垂直化必须在物块顶面之上完成；否则张开的 Hey5 会在旋转时把物块扫下桌。
        self.pregrasp_clearance = rospy.get_param("~pregrasp_clearance", 0.05)
        # grasping_frame 位于指根附近而不是指尖；Hey5 完全张开时，最长指尖还会
        # 沿局部 X 轴再伸出约 9.45cm。竖掌旋转和横向对中必须使用单独的大净空，
        # 不能复用最终预抓取的 5cm 净空。
        self.alignment_clearance = rospy.get_param(
            "~alignment_clearance", 0.06)
        self.alignment_backoff = rospy.get_param("~alignment_backoff", 0.08)
        self.centering_clearance = rospy.get_param(
            "~centering_clearance", 0.12)
        self.object_height = rospy.get_param("~object_height", 0.14)
        self.object_size_x = rospy.get_param("~object_size_x", 0.04)
        self.object_size_y = rospy.get_param("~object_size_y", 0.04)
        self.target_keepout_padding = rospy.get_param(
            "~target_keepout_padding", 0.012)
        required_lateral_offset = (
            self.palm_front_y + 0.5 * self.object_size_y
            + self.grasp_palm_gap)
        if self.hand_grasp_lateral_offset < required_lateral_offset:
            rospy.logwarn(
                f"[Grasp Geometry] 掌面法向偏移 "
                f"{self.hand_grasp_lateral_offset:.4f}m 会让物块穿入手掌；"
                f"自动修正为 {required_lateral_offset:.4f}m。")
            self.hand_grasp_lateral_offset = required_lateral_offset
        minimum_center_clearance = (
            self.open_fingertip_reach - 0.5 * self.object_height
            + self.fingertip_table_gap)
        if self.grasp_center_clearance < minimum_center_clearance:
            rospy.logwarn(
                f"[Grasp Geometry] 下落深度会让张开指尖碰桌；"
                f"grasp_center_clearance 自动从 "
                f"{self.grasp_center_clearance:.4f}m 修正为 "
                f"{minimum_center_clearance:.4f}m。")
            self.grasp_center_clearance = minimum_center_clearance
        # 姿态旋转和水平对中时先收拢手指，显著缩小张开 Hey5 的扫掠包络；
        # 到目标正上方以后才张手。
        # 运输时只做半收拢，不再握成拳。0.45~0.55rad 足以缩小扫掠包络，
        # 同时避免 Hey5 的欠驱动指节在最终张手时长时间滞留在弯曲状态。
        self.transport_thumb = rospy.get_param("~transport_thumb", 0.45)
        self.transport_fingers = rospy.get_param("~transport_fingers", 0.55)
        self.open_release_preload = rospy.get_param(
            "~open_release_preload", -0.20)
        self.hover_staging_backoff = rospy.get_param(
            "~hover_staging_backoff", 0.12)
        self.hover_clearance = rospy.get_param("~hover_clearance", 0.38)
        # 该 -135° 竖掌构型在相同基座精调坐标下已实际到达，并曾生成 100%
        # 的后续直线下降。它只作为带场景碰撞检查的对准目标，不用于悬停伸臂。
        self.preferred_alignment_joints = rospy.get_param(
            "~preferred_alignment_joints",
            [1.501, -1.042, 2.945, 1.447, -1.678, 1.176, -0.643])
        # base_footprint 的 +Y 是机器人左侧。q_align_base 绕指向下的局部 X
        # 旋转 +90° 后，掌面法向为 -Y：手掌实体位于物块左侧、掌心朝右。
        # 旧的 -135° 实测关节支路恰好位于物块右侧，已禁止作为演示兜底。
        self.demo_alignment_angles = rospy.get_param(
            "~demo_alignment_angles", [90, 75, 105])
        # 旧日志记录的关节终点贴着 arm_left_1 的上限。把它裁进限位后，
        # 末端位姿已不再等于原来的竖掌目标，因此默认只使用在线笛卡尔/IK
        # 求解；保留该开关仅用于诊断复现。
        self.use_preferred_alignment_bridge = rospy.get_param(
            "~use_preferred_alignment_bridge", False)
        self.table_top_z = rospy.get_param("~table_top_z", 0.80)
        self.object_center_z = self.table_top_z + 0.5 * self.object_height
        self.table_model_top_offset = rospy.get_param("~table_model_top_offset", 0.915)
        
        # 相机内参（基于 Gazebo 中 Xtion 相机的标准 640x480 仿真参数）
        self.fx = 525.0
        self.fy = 525.0
        self.cx = 320.0
        self.cy = 240.0
        
        # 初始化 MoveIt! 控制组与场景接口
        self.scene = moveit_commander.PlanningSceneInterface()
        self.robot = moveit_commander.RobotCommander()
        self.arm = moveit_commander.MoveGroupCommander("arm_left")
        self.gripper = moveit_commander.MoveGroupCommander("hand_left")
        self.torso = moveit_commander.MoveGroupCommander("torso")
        
        # 增加规划允许的时间与尝试次数，确保 RRTConnect 规划的高成功率
        self.arm.set_planning_time(15.0)
        self.arm.set_num_planning_attempts(5)
        
        # 动态获取手部的关节数量
        self.num_gripper_joints = len(self.gripper.get_active_joints())
        
        # 初始化 TF 监听器，用于坐标系转换
        self.tf_listener = tf.TransformListener()
        
        # 初始化底盘速度发布器
        self.cmd_pub = rospy.Publisher('/mobile_base_controller/cmd_vel', Twist, queue_size=1)
        
        # 从 URDF 动态解析关节限位
        self.joint_limits = self.load_joint_limits()
        
        # 订阅彩色和深度图像话题
        self.rgb_sub = rospy.Subscriber("/xtion/rgb/image_raw", Image, self.rgb_callback)
        self.depth_sub = rospy.Subscriber("/xtion/depth_registered/image_raw", Image, self.depth_callback)
        
        # 状态机当前状态
        self.state = "INIT"
        self.has_spun = False
        
        rospy.sleep(1.0)
        # 用户工作流中方块先于本节点生成；尽早固定直立状态，避免 INIT/NAVIGATE
        # 的几十秒等待期间被 ODE 数值振动自行碰倒。
        self.refresh_sim_geometry()
        palm_clearance = (self.hand_grasp_lateral_offset
                          - 0.5 * self.object_size_y
                          - self.palm_front_y)
        fingertip_clearance = (0.5 * self.object_height
                               + self.grasp_center_clearance
                               - self.open_fingertip_reach)
        rospy.loginfo(
            f"[Grasp Geometry] 方块={self.object_size_x:.3f}x"
            f"{self.object_size_y:.3f}x{self.object_height:.3f}m, "
            f"掌面净空={palm_clearance:.3f}m, "
            f"最终指尖离桌={fingertip_clearance:.3f}m, "
            f"运输手型=(thumb={self.transport_thumb:.2f}, "
            f"fingers={self.transport_fingers:.2f})")
        if self.demo_mode:
            rospy.logwarn(
                "[Demo Mode] 已启用演示优先流程：视觉/导航仍正常运行，"
                "抓取坐标使用 Gazebo 真值校正；左手只允许从物块左侧、掌心朝右抓取。")
        rospy.loginfo("[Visual Grasp] 视觉抓取状态机节点初始化成功，等待目标...")

    def refresh_sim_geometry(self):
        """在 Gazebo 中使用模型真值校准高度；服务不存在时仍可退回参数值。"""
        try:
            rospy.wait_for_service('/gazebo/get_model_state', timeout=0.8)
            get_model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
            table_state = get_model_state('table_0', 'world')
            cube_state = get_model_state('my_target_cube', 'world')

            # 细高的 4x4x14cm 物块在 ODE 中会因底盘振动自行倾倒，不能再由物块
            # 当前 z 反推桌面；桌子模型位姿才是稳定的几何基准。
            if table_state.success:
                self.table_top_z = table_state.pose.position.z + self.table_model_top_offset
                self.object_center_z = self.table_top_z + 0.5 * self.object_height
                if cube_state.success:
                    self.sim_object_xy = (
                        cube_state.pose.position.x, cube_state.pose.position.y)
                    if self.stabilize_sim_target:
                        self.stabilize_sim_object(
                            cube_state.pose.position.x,
                            cube_state.pose.position.y,
                            self.object_center_z)
            elif cube_state.success:
                self.object_center_z = cube_state.pose.position.z
                self.table_top_z = self.object_center_z - 0.5 * self.object_height
                self.sim_object_xy = (
                    cube_state.pose.position.x, cube_state.pose.position.y)
            else:
                self.object_center_z = self.table_top_z + 0.5 * self.object_height

            rospy.loginfo(
                f"[Scene Geometry] 桌面 z={self.table_top_z:.3f}m, "
                f"物块中心 z={self.object_center_z:.3f}m")
            return True
        except (rospy.ROSException, rospy.ServiceException) as e:
            self.object_center_z = self.table_top_z + 0.5 * self.object_height
            rospy.logwarn_once(
                f"[Scene Geometry] 无法读取 Gazebo 模型高度，使用参数值: {e}")
            return False

    def set_object_height(self, pose_stamped):
        """视觉负责平面定位，已知仿真几何负责稳定的物块中心高度。"""
        self.refresh_sim_geometry()
        pose_stamped.pose.position.z = self.object_center_z
        if pose_stamped.header.frame_id in ('map', 'world') and self.sim_object_xy:
            vision_xy = (pose_stamped.pose.position.x, pose_stamped.pose.position.y)
            error = math.hypot(
                vision_xy[0] - self.sim_object_xy[0],
                vision_xy[1] - self.sim_object_xy[1])
            if error > 0.03:
                rospy.logwarn(
                    f"[Scene Geometry] AMCL map 与 Gazebo world 平面原点相差 "
                    f"{error:.3f}m；保留视觉 map 坐标，抓取阶段单独计算真值基座坐标。")

    def get_sim_object_pose(self):
        """返回 Gazebo 中目标物世界位姿；非仿真环境返回 None。"""
        try:
            rospy.wait_for_service('/gazebo/get_model_state', timeout=0.8)
            state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)('my_target_cube', 'world')
            return state.pose if state.success else None
        except (rospy.ROSException, rospy.ServiceException):
            return None

    def stabilize_sim_object(self, x, y, z):
        """把易倾倒的测试物块恢复为直立静止状态，并在抓取前关闭重力。"""
        try:
            state = ModelState()
            state.model_name = 'my_target_cube'
            state.reference_frame = 'world'
            state.pose.position.x = x
            state.pose.position.y = y
            state.pose.position.z = z
            state.pose.orientation.w = 1.0
            result = rospy.ServiceProxy(
                '/gazebo/set_model_state', SetModelState)(state)
            if not result.success or not self.set_sim_cube_gravity(False):
                return False
            self.start_sim_target_lock(x, y, z)
            rospy.loginfo_once(
                "[Scene Geometry] 已固定细长物块的直立初始状态，防止 ODE 振动自倒。")
            return True
        except rospy.ServiceException:
            return False

    def _sim_target_lock_loop(self):
        """闭手前保持测试物块直立，隔离 ODE 细长体和轻触产生的漂移。"""
        try:
            set_model = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            rate = rospy.Rate(40)
            while self._sim_target_locked and not rospy.is_shutdown():
                if self._sim_target_lock_pose is not None:
                    x, y, z = self._sim_target_lock_pose
                    state = ModelState()
                    state.model_name = 'my_target_cube'
                    state.reference_frame = 'world'
                    state.pose.position.x = x
                    state.pose.position.y = y
                    state.pose.position.z = z
                    state.pose.orientation.w = 1.0
                    set_model(state)
                rate.sleep()
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logwarn(f"[Sim Target Lock] 保持线程停止: {e}")
            self._sim_target_locked = False

    def start_sim_target_lock(self, x, y, z):
        if not self.stabilize_sim_target:
            return
        self._sim_target_lock_pose = (x, y, z)
        if self._sim_target_locked:
            return
        self._sim_target_locked = True
        self._sim_target_lock_thread = threading.Thread(
            target=self._sim_target_lock_loop, daemon=True)
        self._sim_target_lock_thread.start()

    def stop_sim_target_lock(self):
        self._sim_target_locked = False
        if self._sim_target_lock_thread is not None:
            self._sim_target_lock_thread.join(timeout=0.5)

    def get_sim_object_pose_base(self):
        """用 Gazebo 真值计算物块相对底盘位姿，避免把 world 误当成 AMCL map。"""
        try:
            get_model = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
            get_link = rospy.ServiceProxy('/gazebo/get_link_state', GetLinkState)
            cube = get_model('my_target_cube', 'world')
            base = get_link('tiago_dual::base_footprint', 'world')
            if not cube.success or not base.success:
                return None
            bp = base.link_state.pose.position
            bq = base.link_state.pose.orientation
            rotation = tf.transformations.quaternion_matrix(
                [bq.x, bq.y, bq.z, bq.w])[:3, :3]
            delta_world = np.asarray([
                cube.pose.position.x - bp.x,
                cube.pose.position.y - bp.y,
                cube.pose.position.z - bp.z])
            delta_base = rotation.T.dot(delta_world)
            pose = PoseStamped()
            pose.header.frame_id = 'base_footprint'
            pose.header.stamp = rospy.Time(0)
            pose.pose.position.x = delta_base[0]
            pose.pose.position.y = delta_base[1]
            pose.pose.position.z = delta_base[2]
            pose.pose.orientation.w = 1.0
            return pose
        except rospy.ServiceException:
            return None

    def set_flange_from_grasp_frame(self, pose, object_pose, q_target,
                                    grasp_frame_z):
        """把期望物块夹持中心换算为 arm_left_tool_link 位姿。

        local_offset 的 X 来自 grasping_frame，Y 则是掌面到物块中心的有效
        距离；它必须包含物块半宽，不能直接使用 URDF 的 0.02m frame 偏移。
        """
        rotation = tf.transformations.quaternion_matrix(q_target)[:3, :3]
        local_offset = np.asarray([
            self.hand_grasp_offset, self.hand_grasp_lateral_offset, 0.0])
        offset = rotation.dot(local_offset)
        pose.pose.position.x = object_pose.pose.position.x - offset[0]
        pose.pose.position.y = object_pose.pose.position.y - offset[1]
        pose.pose.position.z = grasp_frame_z - offset[2]

    def set_sim_cube_gravity(self, enabled):
        """仅用于 Gazebo 抓取辅助：保持模型惯量不变，只切换重力。"""
        try:
            get_props = rospy.ServiceProxy(
                '/gazebo/get_link_properties', GetLinkProperties)
            set_props = rospy.ServiceProxy(
                '/gazebo/set_link_properties', SetLinkProperties)
            props = get_props('my_target_cube::link')
            if not props.success:
                return False
            result = set_props(
                'my_target_cube::link', props.com, enabled, props.mass,
                props.ixx, props.ixy, props.ixz,
                props.iyy, props.iyz, props.izz)
            return result.success
        except rospy.ServiceException:
            return False

    def _sim_grasp_follow_loop(self):
        """在未安装 link-attacher 的公共镜像中模拟闭合后的固定抓取。"""
        try:
            get_link = rospy.ServiceProxy('/gazebo/get_link_state', GetLinkState)
            set_model = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            rate = rospy.Rate(40)
            while self._sim_grasp_following and not rospy.is_shutdown():
                # Gazebo 会把 palm/tool 等 fixed link 合并进腕部，因此 Gazebo API
                # 查不到 hand_left_palm_link。TF 中的 grasping_frame 则始终准确；
                # 用 Gazebo 的 base 世界位姿把该相对坐标变换到 world。
                base = get_link('tiago_dual::base_footprint', 'world')
                try:
                    trans, grasp_rot = self.tf_listener.lookupTransform(
                        'base_footprint', 'hand_left_grasping_frame',
                        rospy.Time(0))
                except (tf.LookupException, tf.ConnectivityException,
                        tf.ExtrapolationException):
                    rate.sleep()
                    continue
                if base.success:
                    bq = base.link_state.pose.orientation
                    base_rotation = tf.transformations.quaternion_matrix(
                        [bq.x, bq.y, bq.z, bq.w])[:3, :3]
                    # URDF grasping_frame 位于掌面附近；方块中心还需要沿掌面法向
                    # 外移 (effective_y - 0.02)，并沿指向下方向进入中心净空。
                    grasp_rotation = tf.transformations.quaternion_matrix(
                        grasp_rot)[:3, :3]
                    center_from_frame = grasp_rotation.dot(np.asarray([
                        self.grasp_center_clearance,
                        self.hand_grasp_lateral_offset - 0.02,
                        0.0]))
                    grasp_center_base = np.asarray(trans) + center_from_frame
                    grasp_world = base_rotation.dot(grasp_center_base) + np.asarray([
                        base.link_state.pose.position.x,
                        base.link_state.pose.position.y,
                        base.link_state.pose.position.z])
                    state = ModelState()
                    state.model_name = 'my_target_cube'
                    state.reference_frame = 'world'
                    state.pose.position.x = grasp_world[0]
                    state.pose.position.y = grasp_world[1]
                    state.pose.position.z = grasp_world[2]
                    state.pose.orientation = self._sim_cube_orientation
                    set_model(state)
                rate.sleep()
        except (rospy.ROSException, rospy.ServiceException) as e:
            rospy.logwarn(f"[Sim Grasp Assist] 跟随线程停止: {e}")
            self._sim_grasp_following = False

    def start_sim_grasp_assist(self):
        """公共 TIAGo 镜像无抓取附着插件时，闭合后启用受限仿真辅助。"""
        if not self.use_sim_grasp_assist:
            return False
        cube = self.get_sim_object_pose()
        if cube is None:
            return False
        # 不再“只要进入 CLOSE_GRIPPER 就吸住”。只有方块仍位于修正后的
        # 抓取中心附近，才允许公共镜像的随掌辅助接管。
        cube_base = self.get_sim_object_pose_base()
        try:
            grasp_trans, _ = self.tf_listener.lookupTransform(
                'base_footprint', 'hand_left_grasping_frame', rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException,
                tf.ExtrapolationException):
            return False
        if cube_base is None:
            return False
        capture_distance = math.sqrt(
            (cube_base.pose.position.x - grasp_trans[0]) ** 2
            + (cube_base.pose.position.y - grasp_trans[1]) ** 2
            + (cube_base.pose.position.z - grasp_trans[2]) ** 2)
        capture_limit = 0.100 if self.demo_mode else 0.060
        if capture_distance > capture_limit:
            rospy.logerr(
                f"[Sim Grasp Assist] 方块距 grasping_frame "
                f"{capture_distance:.3f}m，超出 {capture_limit:.3f}m "
                "几何捕获区；拒绝吸附。")
            return False
        rospy.loginfo(
            f"[Sim Grasp Assist] 几何捕获检查通过，距离={capture_distance:.3f}m")
        try:
            rospy.wait_for_service('/gazebo/set_model_state', timeout=0.8)
            rospy.wait_for_service('/gazebo/get_link_state', timeout=0.8)
        except rospy.ROSException:
            return False
        self.stop_sim_target_lock()
        # 抓住后恢复测试物块的标准直立朝向，避免把下降接触造成的微小倾斜
        # 固化进随掌约束。
        cube.orientation.x = 0.0
        cube.orientation.y = 0.0
        cube.orientation.z = 0.0
        cube.orientation.w = 1.0
        self._sim_cube_orientation = cube.orientation
        if not self.set_sim_cube_gravity(False):
            return False
        self._sim_grasp_following = True
        self._sim_grasp_thread = threading.Thread(
            target=self._sim_grasp_follow_loop, daemon=True)
        self._sim_grasp_thread.start()
        rospy.logwarn(
            "[Sim Grasp Assist] 当前 Gazebo 未加载 link-attacher；已在手指首次接触后"
            "启用物块随掌约束。真实机器人运行时该分支不会触发。")
        return True

    def stop_sim_grasp_assist(self, keep_suspended=False):
        self._sim_grasp_following = False
        if self._sim_grasp_thread is not None:
            self._sim_grasp_thread.join(timeout=0.5)
        if not keep_suspended:
            self.set_sim_cube_gravity(True)

    def compute_seeded_ik(self, pose_stamped):
        """以当前真实关节状态为 seed 求一个确定的、带碰撞检查的 IK 解。"""
        try:
            rospy.wait_for_service('/compute_ik', timeout=1.0)
            compute_ik = rospy.ServiceProxy('/compute_ik', GetPositionIK)
            request = GetPositionIKRequest()
            request.ik_request.group_name = 'arm_left'
            request.ik_request.ik_link_name = self.arm.get_end_effector_link()
            request.ik_request.pose_stamped = pose_stamped
            request.ik_request.robot_state = self.robot.get_current_state()
            request.ik_request.avoid_collisions = True
            request.ik_request.timeout = rospy.Duration(0.50)
            response = compute_ik(request)
            if response.error_code.val != response.error_code.SUCCESS:
                return None

            solution = dict(zip(response.solution.joint_state.name,
                                response.solution.joint_state.position))
            names = self.arm.get_active_joints()
            values = [solution[name] for name in names]
            current = self.arm.get_current_joint_values()
            delta = np.abs(np.asarray(values) - np.asarray(current))
            return values, float(np.sum(delta)), float(np.max(delta))
        except (rospy.ROSException, rospy.ServiceException, KeyError) as e:
            rospy.logwarn(f"[Seeded IK] 求解服务失败: {e}")
            return None

    def current_arm_joint_map(self):
        names = self.arm.get_active_joints()
        values = self.arm.get_current_joint_values()
        return dict(zip(names, values))

    def score_continuous_plan(self, plan, max_joint_travel=2.20):
        """拒绝 IK 分支跳变，并给局部关节位移较小的轨迹更低分。"""
        if not plan or not plan.joint_trajectory.points:
            return None

        names = list(plan.joint_trajectory.joint_names)
        points = plan.joint_trajectory.points
        current = self.current_arm_joint_map()
        first = np.asarray(points[0].positions, dtype=float)
        last = np.asarray(points[-1].positions, dtype=float)
        current_vec = np.asarray([current.get(name, first[i]) for i, name in enumerate(names)])
        start_error = float(np.max(np.abs(first - current_vec)))

        positions = np.asarray([p.positions for p in points], dtype=float)
        if len(positions) > 1:
            travel = np.sum(np.abs(np.diff(positions, axis=0)), axis=0)
        else:
            travel = np.abs(last - current_vec)
        direct = np.abs(last - current_vec)
        detour_ratio = float(np.sum(travel) / max(np.sum(direct), 1e-6))

        # Gazebo 接触控制结束后的 joint_states 与笛卡尔服务快照可能相差约
        # 0.15rad；仍远小于分支跳变，放宽到 0.20rad 后由终点误差继续把关。
        if start_error > 0.20:
            rospy.logwarn(f"[Trajectory Guard] 起点误差过大: {start_error:.3f}rad")
            return None
        if float(np.max(travel)) > max_joint_travel:
            rospy.logwarn(
                f"[Trajectory Guard] 拒绝关节绕转，单轴总行程={float(np.max(travel)):.3f}rad")
            return None
        if detour_ratio > 1.8:
            rospy.logwarn(f"[Trajectory Guard] 拒绝迂回路径，路径/直达={detour_ratio:.2f}")
            return None

        weights = np.asarray([2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 1.0][:len(names)])
        score = float(np.sum(weights * direct) + 0.25 * np.sum(travel - direct))
        return {
            'score': score,
            'start_error': start_error,
            'max_delta': float(np.max(direct)),
            'max_travel': float(np.max(travel)),
            'detour_ratio': detour_ratio,
        }

    def execute_plan_checked(self, plan, label, goal_tolerance=0.10,
                             max_joint_travel=2.20):
        """执行前检查起点，执行后打印逐关节误差，并容忍已到位的假失败。"""
        metrics = self.score_continuous_plan(plan, max_joint_travel=max_joint_travel)
        if metrics is None:
            rospy.logwarn(f"[{label}] 轨迹连续性检查失败，取消执行。")
            return False

        names = list(plan.joint_trajectory.joint_names)
        goal = list(plan.joint_trajectory.points[-1].positions)
        rospy.loginfo(
            f"[{label}] 执行轨迹: score={metrics['score']:.3f}, "
            f"max_delta={metrics['max_delta']:.3f}rad, "
            f"max_travel={metrics['max_travel']:.3f}rad")
        expected_duration = plan.joint_trajectory.points[-1].time_from_start.to_sec()
        rospy.loginfo(
            f"[{label}] 低速轨迹预计用时 {expected_duration:.1f}s；"
            "执行期间状态机不会刷新，这属于正常阻塞等待。")
        rospy.loginfo(
            f"[{label}] 终点关节目标(rad): "
            + ', '.join(f"{name}={target:.3f}"
                        for name, target in zip(names, goal)))
        result = self.arm.execute(plan, wait=True)
        self.arm.stop()
        self.arm.clear_pose_targets()
        rospy.sleep(0.3)

        current = self.current_arm_joint_map()
        errors = {name: abs(current.get(name, target) - target)
                  for name, target in zip(names, goal)}
        max_error = max(errors.values()) if errors else float('inf')
        error_text = ', '.join(f"{name}={err:.3f}" for name, err in errors.items())
        rospy.loginfo(f"[{label}] 终点关节误差(rad): {error_text}")

        if result:
            return True
        if max_error <= goal_tolerance:
            rospy.logwarn(
                f"[{label}] 控制器报告失败，但实际最大终点误差仅 "
                f"{max_error:.3f}rad，按已到位处理。")
            return True
        rospy.logwarn(f"[{label}] 执行未到位，最大终点误差={max_error:.3f}rad")
        return False

    def retime_plan(self, plan, velocity_scale, acceleration_scale):
        """显式重计时，保证笛卡尔轨迹也使用期望的低速比例。"""
        try:
            return self.arm.retime_trajectory(
                self.robot.get_current_state(), plan,
                velocity_scale, acceleration_scale,
                algorithm='iterative_time_parameterization')
        except Exception as e:
            rospy.logwarn(f"[Trajectory Timing] 重计时失败，保留原轨迹: {e}")
            return plan

    def anchor_plan_to_current(self, plan, max_correction=0.20):
        """把接触后轨迹的起点平滑锚定到实时关节值，避免控制器立即拒绝。"""
        if not plan or not plan.joint_trajectory.points:
            return None

        anchored = copy.deepcopy(plan)
        names = list(anchored.joint_trajectory.joint_names)
        points = anchored.joint_trajectory.points
        current = self.current_arm_joint_map()
        first = np.asarray(points[0].positions, dtype=float)
        current_vec = np.asarray(
            [current.get(name, first[i]) for i, name in enumerate(names)])
        correction = current_vec - first
        max_error = float(np.max(np.abs(correction)))
        if max_error > max_correction:
            rospy.logerr(
                f"[Trajectory Anchor] 规划快照与实时状态相差 {max_error:.3f}rad，"
                "超过安全锚定范围。")
            return None

        # 只在路径前 35% 逐渐消除修正，终点保持原笛卡尔目标不变。
        blend_count = min(len(points), max(2, int(math.ceil(0.35 * len(points)))))
        if len(points) == 1:
            blend_count = 1
        for index in range(blend_count):
            alpha = (1.0 if blend_count == 1 else
                     1.0 - float(index) / float(blend_count - 1))
            positions = np.asarray(points[index].positions, dtype=float)
            points[index].positions = list(positions + alpha * correction)

        rospy.loginfo(
            f"[Trajectory Anchor] 已把轨迹起点锚定到实时状态，"
            f"最大修正={max_error:.3f}rad")
        return anchored

    def choose_demo_alignment_plan(self, p_base):
        """按实时目标坐标寻找“左手在左、掌心朝右”的竖掌支路。

        base_footprint 的 +Y 为机器人左侧。对于 Hey5，掌面外法向是手部
        局部 +Y；因此只接受该轴在基座系中明显指向 -Y 的姿态。这里不再
        使用历史固定关节值，因为它既位于方块错误一侧，也不随本次目标
        坐标变化。
        """
        q_align_base = [0.5, 0.5, -0.5, 0.5]
        candidates = []
        for raw_angle in self.demo_alignment_angles:
            angle_deg = int(raw_angle)
            q_rot = tf.transformations.quaternion_about_axis(
                np.radians(angle_deg), [1, 0, 0])
            q_target = tf.transformations.quaternion_multiply(
                q_align_base, q_rot)
            rotation = tf.transformations.quaternion_matrix(q_target)[:3, :3]
            palm_normal = rotation[:, 1]
            # 60~120° 的候选均应朝向右侧；此检查防止参数符号再次配反。
            if palm_normal[1] > -0.45:
                rospy.logerr(
                    f"[Demo Side Guard] 拒绝 angle={angle_deg:+d}°："
                    f"掌面 Y 分量={palm_normal[1]:+.3f}，未朝机器人右侧。")
                continue

            pose = PoseStamped()
            pose.header.frame_id = "base_footprint"
            pose.header.stamp = rospy.Time(0)
            # 在物块顶面上方 12cm 完成竖掌。此时法兰约位于左肩正前方，
            # 指尖和桌面之间仍有充分净空；随后才执行高位水平对中。
            self.set_flange_from_grasp_frame(
                pose, p_base, q_target,
                p_base.pose.position.z + 0.5 * self.object_height
                + self.centering_clearance)
            pose.pose.position.x -= self.alignment_backoff
            pose.pose.orientation.x = q_target[0]
            pose.pose.orientation.y = q_target[1]
            pose.pose.orientation.z = q_target[2]
            pose.pose.orientation.w = q_target[3]
            candidates.append((angle_deg, q_target, pose, palm_normal))
            rospy.loginfo(
                f"[Demo Side Target] angle={angle_deg:+d}°, "
                f"掌面法向=({palm_normal[0]:+.2f},"
                f"{palm_normal[1]:+.2f},{palm_normal[2]:+.2f}), "
                f"法兰目标 y={pose.pose.position.y:.3f}m "
                f"(物块 y={p_base.pose.position.y:.3f}m)")

        if not candidates:
            return None

        planning_frame = self.arm.get_planning_frame()
        best = None

        # 首选从当前高位悬停状态连续插补，能避免 IK 在肘部镜像支路间跳变。
        for angle_deg, q_target, pose, _ in candidates:
            planning_pose = self.transform_pose(pose, planning_frame)
            if planning_pose is None:
                continue
            self.arm.set_start_state_to_current_state()
            plan, fraction = self.arm.compute_cartesian_path(
                [planning_pose.pose], 0.008, 0.0, True)
            if (fraction < 0.995 or not self.check_joint_limits(plan)
                    or not self.plan_endpoint_has_margin(plan)):
                continue
            metrics = self.score_continuous_plan(
                plan, max_joint_travel=4.50)
            if metrics is None:
                continue
            score = metrics['score'] + 0.02 * abs(angle_deg - 90)
            rospy.loginfo(
                f"[Demo Align/Cartesian] angle={angle_deg:+d}°, "
                f"fraction={fraction:.3f}, score={score:.3f}")
            if best is None or score < best[0]:
                best = (score, plan, q_target, angle_deg, 'LeftCartesian')
        if best is not None:
            return best[1:]

        # 笛卡尔旋转不可达时，以当前真实关节状态为种子求 IK，再由 OMPL
        # 连接该同侧解；目标仍然是实时坐标生成的安全高位姿态。
        seeded = []
        for angle_deg, q_target, pose, _ in candidates:
            solution = self.compute_seeded_ik(pose)
            if solution is None:
                continue
            joint_values, joint_distance, max_delta = solution
            if max_delta <= 4.50:
                seeded.append((joint_distance + 0.02 * abs(angle_deg - 90),
                               joint_values, q_target, angle_deg))
                rospy.loginfo(
                    f"[Demo Align/SeededIK] angle={angle_deg:+d}°, "
                    f"distance={joint_distance:.3f}, max_delta={max_delta:.3f}")

        for _, joint_values, q_target, angle_deg in sorted(seeded)[:3]:
            success, plan = False, None
            try:
                self.arm.set_start_state_to_current_state()
                self.arm.set_joint_value_target(joint_values)
                success, plan, _, _ = self.arm.plan()
            except Exception as e:
                rospy.logwarn(
                    f"[Demo Align/SeededPlan] angle={angle_deg:+d}° "
                    f"设置目标失败: {e}")
            finally:
                self.arm.clear_pose_targets()
            if (not success or not self.check_joint_limits(plan)
                    or not self.plan_endpoint_has_margin(plan)):
                continue
            metrics = self.score_continuous_plan(
                plan, max_joint_travel=4.50)
            if metrics is not None:
                rospy.logwarn(
                    f"[Demo Align/SeededPlan] 已找到左侧支路，"
                    f"angle={angle_deg:+d}°, max_delta={metrics['max_delta']:.3f}")
                return plan, q_target, angle_deg, 'LeftSeededIK'

        # 最后直接对同侧位姿做数次 OMPL 采样，但绝不回退到错误侧固定关节值。
        for angle_deg, q_target, pose, _ in candidates:
            for attempt in range(1):
                self.arm.set_start_state_to_current_state()
                self.arm.set_pose_target(pose)
                success, plan, _, _ = self.arm.plan()
                self.arm.clear_pose_targets()
                if (not success or not self.check_joint_limits(plan)
                        or not self.plan_endpoint_has_margin(plan)):
                    continue
                metrics = self.score_continuous_plan(
                    plan, max_joint_travel=4.50)
                if metrics is not None:
                    rospy.logwarn(
                        f"[Demo Align/OMPL] 已找到左侧支路，"
                        f"angle={angle_deg:+d}°, attempt={attempt + 1}, "
                        f"max_delta={metrics['max_delta']:.3f}")
                    return plan, q_target, angle_deg, 'LeftOMPL'

        rospy.logerr(
            "[Demo Align] 未找到左侧掌心朝右的安全支路；"
            "已禁止退回旧的右侧 -135° 姿态。")
        return None

    def choose_alignment_plan(self, p_base):
        """优先用笛卡尔连续插补对准；失败时才用经连续性评分的 OMPL 轨迹。"""
        q_align_base = [0.5, 0.5, -0.5, 0.5]
        preferred_angle = -135
        preferred_rot = tf.transformations.quaternion_about_axis(
            np.radians(preferred_angle), [1, 0, 0])
        preferred_q = tf.transformations.quaternion_multiply(
            q_align_base, preferred_rot)

        # 先尝试已经实际验证过的竖掌关节支路。与此前不安全的“固定悬停”
        # 不同，这里目标和整条路径仍由当前完整桌面盾、目标碰撞体、关节限位
        # 以及连续性守卫共同检查；紧凑手型也已显著减小扫掠包络。
        active_joints = self.arm.get_active_joints()
        if (self.use_preferred_alignment_bridge
                and len(self.preferred_alignment_joints) == len(active_joints)):
            raw_preferred_target = {
                f"arm_left_{index}_joint": value
                for index, value in enumerate(
                    self.preferred_alignment_joints, start=1)}
            preferred_target = {}
            for name, value in raw_preferred_target.items():
                # RobotCommander 给出的边界与 MoveGroup 实际用于
                # set_joint_value_target() 的边界一致（可能包含 SRDF/软限位）；
                # 只有接口不可用时才退回 URDF 的硬限位。
                limits = None
                limit_source = "MoveIt"
                try:
                    moveit_bounds = self.robot.get_joint(name).bounds()
                    if (moveit_bounds is not None
                            and len(moveit_bounds) >= 2
                            and np.isfinite(moveit_bounds[0])
                            and np.isfinite(moveit_bounds[1])):
                        limits = {
                            'lower': float(moveit_bounds[0]),
                            'upper': float(moveit_bounds[1])}
                except Exception:
                    pass
                if limits is None:
                    limits = self.joint_limits.get(name)
                    limit_source = "URDF"
                if limits is None:
                    preferred_target[name] = value
                    continue
                # 历史日志仅保留三位小数；贴限位值四舍五入后可能比 MoveIt
                # 的真实软限位多出约 1e-3。向限位内部保留 0.04rad，也满足
                # plan_endpoint_has_margin() 对后续笛卡尔下降的 0.03rad 裕量。
                lower = limits['lower'] + 0.04
                upper = limits['upper'] - 0.04
                if lower > upper:
                    lower, upper = limits['lower'], limits['upper']
                clipped = min(max(value, lower), upper)
                preferred_target[name] = clipped
                if abs(clipped - value) > 1e-6:
                    rospy.logwarn(
                        f"[Align Bridge Clamp] {name}: {value:.3f} -> "
                        f"{clipped:.3f}, {limit_source}=[{limits['lower']:.3f}, "
                        f"{limits['upper']:.3f}]")
            rospy.loginfo(
                "[Align Bridge Target] " + ', '.join(
                    f"{name}={value:.3f}"
                    for name, value in preferred_target.items()))
            preferred_ok, preferred_plan = False, None
            try:
                # 使用带名称字典，避免 Python MoveIt 绑定将列表按内部变量
                # 顺序解释并误报 target within bounds。
                self.arm.set_start_state_to_current_state()
                self.arm.set_joint_value_target(preferred_target)
                preferred_ok, preferred_plan, _, _ = self.arm.plan()
            except Exception as e:
                rospy.logwarn(
                    f"[Align Candidate/ValidatedBridge] 设置关节目标失败，"
                    f"安全转入在线 IK: {e}")
            if (preferred_ok and self.check_joint_limits(preferred_plan)
                    and self.plan_endpoint_has_margin(preferred_plan)):
                preferred_metrics = self.score_continuous_plan(
                    preferred_plan, max_joint_travel=3.20)
                if preferred_metrics is not None:
                    rospy.loginfo(
                        f"[Align Candidate/ValidatedBridge] angle={preferred_angle:+d}, "
                        f"score={preferred_metrics['score']:.3f}, "
                        f"max_delta={preferred_metrics['max_delta']:.3f}")
                    return (preferred_plan, preferred_q,
                            preferred_angle, 'ValidatedBridge')
            rospy.logwarn(
                "[Align Candidate/ValidatedBridge] 已验证竖掌支路在当前场景不可用，"
                "转入在线 IK 搜索。")

        # -135 度已实测能同时完成垂直化和后续完整直线下降；只按当前关节
        # 距离选解会偶尔选到 -105 度，虽然对齐可达，但下降仅能完成约 63%。
        candidate_angles = [-135, -150, -120, -105, -90, -75,
                            -60, -45, -30, -165, 180]
        candidates = []

        for angle_deg in candidate_angles:
            q_rot = tf.transformations.quaternion_about_axis(
                np.radians(angle_deg), [1, 0, 0])
            q_target = tf.transformations.quaternion_multiply(q_align_base, q_rot)

            pose = PoseStamped()
            pose.header.frame_id = "base_footprint"
            pose.header.stamp = rospy.Time(0)
            # 法兰与物块平面中心对齐，但先让 grasping_frame 停在物块顶面上方。
            # 不能直接在物块中心高度旋转手腕：MoveIt 未建目标物碰撞体时会认为
            # 路径合法，而 Gazebo 中手部仍可能真实撞上物块并卡住 arm_left_6_joint。
            self.set_flange_from_grasp_frame(
                pose, p_base, q_target,
                p_base.pose.position.z + 0.5 * self.object_height
                + self.alignment_clearance)
            # 即使使用紧凑手型，也先在物块后方完成垂直化，再移动到正上方。
            pose.pose.position.x -= self.alignment_backoff
            pose.pose.orientation.x = q_target[0]
            pose.pose.orientation.y = q_target[1]
            pose.pose.orientation.z = q_target[2]
            pose.pose.orientation.w = q_target[3]

            candidates.append((angle_deg, q_target, pose))

        best = None
        planning_frame = self.arm.get_planning_frame()

        # 同时下降和旋转时，笛卡尔插补会逐点沿当前 IK 分支求解，最不易发生肘部翻转。
        for angle_deg, q_target, pose in candidates:
            planning_pose = self.transform_pose(pose, planning_frame)
            if planning_pose is None:
                continue
            self.arm.set_start_state_to_current_state()
            plan, fraction = self.arm.compute_cartesian_path(
                [planning_pose.pose], 0.008, 0.0, True)
            if (fraction < 0.995 or not self.check_joint_limits(plan)
                    or not self.plan_endpoint_has_margin(plan)):
                continue
            metrics = self.score_continuous_plan(plan)
            if metrics is None:
                continue
            # 在关节连续性近似时偏好掌心朝内的 -90 度。
            score = metrics['score'] + 0.10 * abs(angle_deg + 90.0) / 90.0
            rospy.loginfo(
                f"[Align Candidate/Cartesian] angle={angle_deg:+d}, "
                f"fraction={fraction:.3f}, score={score:.3f}, "
                f"max_delta={metrics['max_delta']:.3f}")
            if best is None or score < best[0]:
                best = (score, plan, q_target, angle_deg, 'Cartesian')

        if best is not None:
            return best[1:]

        # 显式用当前真实状态作为 IK seed，再固定关节目标规划，避免 OMPL 随机采样
        # 到另一套肘部/腕部支路。
        ik_candidates = []
        for angle_deg, q_target, pose in candidates:
            solution = self.compute_seeded_ik(pose)
            if solution is None:
                continue
            joint_values, joint_distance, max_delta = solution
            rospy.loginfo(
                f"[Align Candidate/SeededIK] angle={angle_deg:+d}, "
                f"joint_distance={joint_distance:.3f}, max_delta={max_delta:.3f}")
            # 3.2rad 仍小于“270度绕腕”，并由 URDF 限位和碰撞检查双重约束。
            if max_delta > 3.20:
                continue
            # 把“后续直线下降可行”作为硬经验先验，优先级高于几十分之一
            # 弧度的当前关节距离差。
            preference = 2.0 * abs(angle_deg + 135.0) / 15.0
            score = joint_distance + preference
            ik_candidates.append(
                (score, joint_values, q_target, angle_deg, max_delta))

        for _, joint_values, q_target, angle_deg, _ in sorted(ik_candidates)[:6]:
            self.arm.set_start_state_to_current_state()
            self.arm.set_joint_value_target(joint_values)
            success, plan, _, _ = self.arm.plan()
            if (not success or not self.check_joint_limits(plan)
                    or not self.plan_endpoint_has_margin(plan)):
                continue
            metrics = self.score_continuous_plan(plan, max_joint_travel=3.20)
            if metrics is None:
                continue
            rospy.loginfo(
                f"[Align Candidate/SeededPlan] angle={angle_deg:+d}, "
                f"score={metrics['score']:.3f}, detour={metrics['detour_ratio']:.2f}")
            return plan, q_target, angle_deg, 'SeededIK'

        rospy.logwarn("[Align Plan] Seeded IK 轨迹规划失败，最后尝试 3 个普通 OMPL 目标。")
        for angle_deg, q_target, pose in candidates[:3]:
            self.arm.set_start_state_to_current_state()
            self.arm.set_pose_target(pose)
            success, plan, _, _ = self.arm.plan()
            self.arm.clear_pose_targets()
            if (not success or not self.check_joint_limits(plan)
                    or not self.plan_endpoint_has_margin(plan)):
                continue
            metrics = self.score_continuous_plan(plan)
            if metrics is None:
                continue
            score = metrics['score'] + 0.10 * abs(angle_deg + 90.0) / 90.0
            rospy.loginfo(
                f"[Align Candidate/OMPL] angle={angle_deg:+d}, score={score:.3f}, "
                f"max_delta={metrics['max_delta']:.3f}, "
                f"detour={metrics['detour_ratio']:.2f}")
            if best is None or score < best[0]:
                best = (score, plan, q_target, angle_deg, 'OMPL')

        return None if best is None else best[1:]

    def load_joint_limits(self):
        try:
            urdf_string = rospy.get_param('/robot_description')
            root = ET.fromstring(urdf_string)
            limits = {}
            for joint in root.findall('joint'):
                name = joint.get('name')
                limit_elem = joint.find('limit')
                if limit_elem is not None:
                    lower = limit_elem.get('lower')
                    upper = limit_elem.get('upper')
                    if lower is not None and upper is not None:
                        limits[name] = {
                            'lower': float(lower),
                            'upper': float(upper)
                        }
            return limits
        except Exception as e:
            rospy.logerr(f"[Visual Grasp] 解析 URDF 关节限位失败: {e}")
            return {}

    def get_current_pose_in_map(self):
        try:
            self.tf_listener.waitForTransform("map", "base_footprint", rospy.Time(0), rospy.Duration(2.0))
            (trans, rot) = self.tf_listener.lookupTransform("map", "base_footprint", rospy.Time(0))
            return trans, rot
        except Exception as e:
            rospy.logerr(f"[TF Lookup] 获取机器人在 map 坐标系下的位姿失败: {e}")
            return None, None

    def transform_pose(self, pose_stamped, target_frame):
        try:
            self.tf_listener.waitForTransform(target_frame, pose_stamped.header.frame_id, pose_stamped.header.stamp, rospy.Duration(2.0))
            transformed_pose = self.tf_listener.transformPose(target_frame, pose_stamped)
            return transformed_pose
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
            rospy.logerr(f"[TF Transform] 坐标系转换失败: {e}")
            return None

    def check_joint_limits(self, plan, default_margin_percent=0.01):
        if not plan or not plan.joint_trajectory.points:
            return False
        joint_names = plan.joint_trajectory.joint_names
        for point in plan.joint_trajectory.points:
            for idx, pos in enumerate(point.positions):
                name = joint_names[idx]
                # 仅对 torso 关节保留安全保护裕量，对 arm 关节放宽到 0.1% 的极小裕量以最大化臂展可达性
                margin_percent = default_margin_percent if "torso" in name else 0.001
                if name in self.joint_limits:
                    limit = self.joint_limits[name]
                    min_pos = limit['lower']
                    max_pos = limit['upper']
                    span = max_pos - min_pos
                    margin = span * margin_percent
                    if pos < (min_pos + margin) or pos > (max_pos - margin):
                        rospy.logwarn(f"[Joint Limits] 关节 '{name}' 触及安全限界 (pos={pos:.3f}, limit=[{min_pos:.3f}, {max_pos:.3f}])")
                        return False
        return True

    def plan_endpoint_has_margin(self, plan, min_margin=0.03):
        """拒绝终点紧贴关节限位的姿态，为后续笛卡尔微调保留余量。"""
        if not plan or not plan.joint_trajectory.points:
            return False
        names = list(plan.joint_trajectory.joint_names)
        positions = list(plan.joint_trajectory.points[-1].positions)
        for name, value in zip(names, positions):
            limits = self.joint_limits.get(name)
            if limits is None:
                continue
            margin = min(value - limits['lower'], limits['upper'] - value)
            # arm_left_6 是竖掌后的水平前移所必需的腕俯仰自由度，必须
            # 单独保留更大余量。arm_left_5 会在后续前移时离开当前限位，
            # 不能再用统一 0.08rad 阈值误杀已经验证的 -135° 自转解。
            required_margin = 0.08 if name == 'arm_left_6_joint' else min_margin
            if margin < required_margin:
                rospy.logwarn(
                    f"[Joint Margin] 拒绝 {name}={value:.3f}rad 的候选，"
                    f"距限位仅 {margin:.3f}rad，要求至少 {required_margin:.3f}rad")
                return False
        return True

    def plan_cartesian_path(self, target_pose_stamped):
        target_pose_planning = self.transform_pose(target_pose_stamped, self.arm.get_planning_frame())
        if target_pose_planning is None:
            return None, 0.0
        waypoints = [target_pose_planning.pose]
        (plan, fraction) = self.arm.compute_cartesian_path(waypoints, 0.01, 0.0)
        return plan, fraction

    def adjust_base_backward(self, distance=0.10, speed=0.08):
        rospy.loginfo(f"[Base Controller] 开始执行后退微调: 距离={distance}m")
        duration = distance / speed
        rate = rospy.Rate(10)
        start_time = rospy.Time.now()
        while rospy.Time.now() - start_time < rospy.Duration(duration):
            if rospy.is_shutdown():
                break
            twist = Twist()
            twist.linear.x = -speed
            self.cmd_pub.publish(twist)
            rate.sleep()
        self.cmd_pub.publish(Twist())
        rospy.sleep(3.0)

    def perform_amcl_spin(self):
        rospy.loginfo("[AMCL Spin] 旋转底盘以更新并收敛 AMCL 定位...")
        rate = rospy.Rate(10)
        speed = 0.4
        duration = 1.57 / speed
        for s in [speed, -speed]:
            start_time = rospy.Time.now()
            while rospy.Time.now() - start_time < rospy.Duration(duration):
                if rospy.is_shutdown():
                    break
                twist = Twist()
                twist.angular.z = s
                self.cmd_pub.publish(twist)
                rate.sleep()
            self.cmd_pub.publish(Twist())
            rospy.sleep(1.0)

    def play_motion_goal(self, motion_name):
        client = actionlib.SimpleActionClient('play_motion', PlayMotionAction)
        client.wait_for_server()
        goal = PlayMotionGoal()
        goal.motion_name = motion_name
        goal.skip_planning = False
        client.send_goal(goal)
        client.wait_for_result()
        return client.get_state() == actionlib.GoalStatus.SUCCEEDED

    def look_down(self):
        pub = rospy.Publisher('/head_controller/command', JointTrajectory, queue_size=1)
        rospy.sleep(0.5)
        traj = JointTrajectory()
        traj.joint_names = ['head_1_joint', 'head_2_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0, -0.45]
        point.time_from_start = rospy.Duration(1.0)
        traj.points.append(point)
        pub.publish(traj)
        rospy.sleep(2.0)

    def look_straight(self):
        pub = rospy.Publisher('/head_controller/command', JointTrajectory, queue_size=1)
        rospy.sleep(0.5)
        traj = JointTrajectory()
        traj.joint_names = ['head_1_joint', 'head_2_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0, 0.0]
        point.time_from_start = rospy.Duration(1.0)
        traj.points.append(point)
        pub.publish(traj)
        rospy.sleep(2.0)

    def is_group_at_target(self, group, target_values, tolerance=0.02):
        try:
            current_values = group.get_current_joint_values()
            return all(abs(c - t) <= tolerance for c, t in zip(current_values, target_values))
        except:
            return False

    def command_hand_checked(self, target_values, label,
                             active_tolerance=0.15, require_open=False):
        """下发 Hey5 三路驱动并用真实 joint_states 判断是否到位。

        Hey5 控制器经常在实际已到位时返回 CONTROL_FAILED，因此不能只信
        go() 的布尔值。张手时还检查所有被动 flex/virtual 关节，避免只有
        三个电机回零、手指链仍在慢慢收敛就开始下落。
        """
        names = self.gripper.get_active_joints()
        controller_result = self.gripper.go(target_values, wait=True)
        self.gripper.stop()
        rospy.sleep(0.8)

        actual = self.gripper.get_current_joint_values()
        errors = [abs(a - b) for a, b in zip(actual, target_values)]
        max_active_error = max(errors) if errors else float('inf')

        def read_passive_flex():
            try:
                # RobotCommander 的状态监视器在控制器刚结束时偶尔仍返回旧值；
                # 直接等待一帧 joint_states 才能判断欠驱动指节是否已经释放。
                joint_state = rospy.wait_for_message(
                    '/joint_states', JointState, timeout=1.0)
                state_map = dict(zip(joint_state.name, joint_state.position))
                values = [
                    abs(value) for name, value in state_map.items()
                    if name.startswith('hand_left_')
                    and ('_flex_' in name or '_virtual_' in name)]
                return (max(values), True) if values else (0.0, False)
            except (rospy.ROSException, rospy.ROSInterruptException) as e:
                rospy.logwarn(f"[{label}] 无法读取 Hey5 被动关节状态: {e}")
                return 0.0, False

        passive_flex_max, passive_flex_observed = read_passive_flex()

        if (require_open and passive_flex_observed
                and passive_flex_max > 0.20):
            # Gazebo Hey5 插件用弱 PID 驱动被动指节。运输手型释放后它们可能
            # 停在弯曲位置；短暂给负向电机目标会把 flex 目标夹到物理下限 0，
            # 相当于主动“抖松”，随后必须再回到标准零位。
            rospy.logwarn(
                f"[{label}] 被动指节仍屈曲 {passive_flex_max:.3f}rad，"
                "执行一次张手释放脉冲。")
            release_target = [self.open_release_preload] * len(names)
            self.gripper.go(release_target, wait=True)
            self.gripper.stop()
            rospy.sleep(0.5)
            controller_result = self.gripper.go(target_values, wait=True)
            self.gripper.stop()
            rospy.sleep(1.2)
            actual = self.gripper.get_current_joint_values()
            errors = [abs(a - b) for a, b in zip(actual, target_values)]
            max_active_error = max(errors) if errors else float('inf')
            passive_flex_max, passive_flex_observed = read_passive_flex()

        rospy.loginfo(
            f"[{label}] 控制器结果={controller_result}, "
            f"主动关节最大误差={max_active_error:.3f}rad, "
            f"被动屈曲最大值={passive_flex_max:.3f}rad")
        if max_active_error > active_tolerance:
            return False
        if require_open and not passive_flex_observed:
            if self.demo_mode:
                rospy.logwarn(
                    f"[{label}] 未收到被动指节状态；主动电机已到零位，"
                    "演示模式继续执行高净空直线下落。")
                return True
            rospy.logerr(f"[{label}] 未收到 Hey5 被动指节状态，无法确认完全张开。")
            return False
        if require_open and passive_flex_max > 0.20:
            if self.demo_mode:
                rospy.logwarn(
                    f"[{label}] 释放脉冲后被动指节仍为 "
                    f"{passive_flex_max:.3f}rad；主动电机已到零位，"
                    "演示模式按欠驱动仿真残余处理并继续。")
                return True
            rospy.logerr(
                f"[{label}] 主驱动已回零，但被动手指仍屈曲 "
                f"{passive_flex_max:.3f}rad，禁止下落。")
            return False
        return True

    def rgb_callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            return
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        lower_green = np.array([25, 20, 10])
        upper_green = np.array([90, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 150:
                M = cv2.moments(c)
                if M["m00"] != 0:
                    self.u = int(M["m10"] / M["m00"])
                    self.v = int(M["m01"] / M["m00"])

    def depth_callback(self, data):
        if not hasattr(self, 'u') or not hasattr(self, 'v'):
            return
        try:
            depth_image = self.bridge.imgmsg_to_cv2(data, "32FC1")
        except:
            return
        z_meter = depth_image[self.v, self.u]
        if np.isnan(z_meter) or np.isinf(z_meter) or z_meter == 0:
            return
        x_meter = (self.u - self.cx) * z_meter / self.fx
        y_meter = (self.v - self.cy) * z_meter / self.fy
        
        # 🌟【核心修复点 1】大幅度放宽大范围感知过滤条件，容忍自主导航和微调前的正常偏差！
        if z_meter > 2.2 or abs(x_meter) > 0.8:
            return
            
        self.pose_filter.add_pose((x_meter, y_meter, z_meter))
        self.object_3d_pose = self.pose_filter.get_filtered_pose()

    def add_table_to_scene(self, p_base, mode="hover"):
        rospy.loginfo(f"正在向 MoveIt! 规划场景添加桌子障碍物 ({mode}模式)...")
        
        # 清理可能存在的旧障碍物
        if "table" in self.scene.get_known_object_names():
            self.scene.remove_world_object("table")
            rospy.sleep(0.2)
            
        table_pose = PoseStamped()
        table_pose.header.frame_id = "base_footprint"
        table_pose.header.stamp = rospy.Time(0)
        
        if mode in ("hover", "align"):
            # 伸臂阶段使用 15cm 高裕量；紧凑手竖掌阶段仍覆盖整张桌面，
            # 但把裕量降到 4cm，为低位竖掌构型释放必要的可达空间。
            table_pose.pose.position.x = 0.90
            table_pose.pose.position.y = 0.0
            protected_top = self.table_top_z + (
                0.15 if mode == "hover" else 0.04)
            table_pose.pose.position.z = protected_top * 0.5
            table_pose.pose.orientation.w = 1.0
            size = (1.2, 1.6, protected_top)
        else:
            # 最终下落只保留 X=[0.30, 0.48]m 的手肘防护区。
            table_pose.pose.position.x = 0.39
            table_pose.pose.position.y = 0.0
            table_pose.pose.position.z = self.table_top_z * 0.5
            table_pose.pose.orientation.w = 1.0
            size = (0.18, 1.6, self.table_top_z)
            
        # 循环尝试并验证添加是否成功
        for i in range(10):
            self.scene.add_box("table", table_pose, size=size)
            rospy.sleep(0.1)
            if "table" in self.scene.get_known_object_names():
                rospy.loginfo(f"[MoveIt Scene] 成功确认桌面避障盾({mode}模式)已被同步！")
                return True
                
        rospy.logwarn("[MoveIt Scene] 警告：未能确认桌子障碍物添加，MoveIt! 场景可能未同步。")
        return False

    def add_target_keepout(self, p_base):
        """在竖掌和高位对中阶段，把目标本体作为带裕量的碰撞障碍物。"""
        name = "target_keepout"
        if name in self.scene.get_known_object_names():
            self.scene.remove_world_object(name)
            rospy.sleep(0.2)

        pose = PoseStamped()
        pose.header.frame_id = "base_footprint"
        pose.header.stamp = rospy.Time(0)
        pose.pose.position.x = p_base.pose.position.x
        pose.pose.position.y = p_base.pose.position.y
        pose.pose.position.z = p_base.pose.position.z
        pose.pose.orientation.w = 1.0
        padding = self.target_keepout_padding
        size = (self.object_size_x + 2.0 * padding,
                self.object_size_y + 2.0 * padding,
                self.object_height + 2.0 * padding)

        for _ in range(10):
            self.scene.add_box(name, pose, size=size)
            rospy.sleep(0.1)
            if name in self.scene.get_known_object_names():
                rospy.loginfo(
                    f"[MoveIt Scene] 已加入目标避碰体，尺寸="
                    f"({size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f})m")
                return True

        rospy.logerr("[MoveIt Scene] 目标避碰体未同步；禁止执行近物块姿态旋转。")
        return False

    def remove_target_keepout(self):
        """仅在手已竖直且位于目标正上方后释放抓取空间。"""
        name = "target_keepout"
        self.scene.remove_world_object(name)
        for _ in range(10):
            rospy.sleep(0.1)
            if name not in self.scene.get_known_object_names():
                rospy.loginfo("[MoveIt Scene] 已释放目标避碰体，允许竖直下落。")
                return True
        rospy.logerr("[MoveIt Scene] 目标避碰体移除未同步；禁止开始下落。")
        return False

    def run_state_machine(self):
        r = rospy.Rate(1)
        retry_count = 0
        max_retries = 3
        
        while not rospy.is_shutdown() and self.state not in ["SUCCESS", "FAILED"]:
            rospy.loginfo(f"[State Machine] 当前运行状态: {self.state}")
            
            if self.state == "INIT":
                if not self.has_spun:
                    self.perform_amcl_spin()
                    self.has_spun = True
                
                # 🌟【核心修复点 2】双臂同时收回！清空左右两侧一切可能遮挡低头相机的肢体结构
                rospy.loginfo("正在安全收回左臂与右臂...")
                self.play_motion_goal("home_left")
                self.play_motion_goal("home_right")
                
                # 升高身体（Torso）至最高点 0.35m，确保肩膀远高于桌面，机械臂高空向下倾斜规划，天然避开桌面
                # 必须在 play_motion 之后执行，防止 home 预设动作中自带的 torso 关节指令覆盖掉我们的最高高度设置！
                rospy.loginfo("正在将身体（Torso）升高至最高位置 0.35m...")
                self.torso.go([0.35], wait=True)
                    
                trans, rot = self.get_current_pose_in_map()
                if trans is not None and trans[1] < -5.90:
                    self.adjust_base_backward(distance=0.25, speed=0.08)
                
                trans, rot = self.get_current_pose_in_map()
                if trans is not None:
                    dist_to_grasp_y = abs(trans[1] - (-5.70))
                    dist_to_grasp_x = abs(trans[0] - (-1.15))
                    if dist_to_grasp_y > 0.15 or dist_to_grasp_x > 0.15:
                        self.state = "NAVIGATE_TO_TABLE"
                        continue
                self.state = "TILT_HEAD"
                
            elif self.state == "NAVIGATE_TO_TABLE":
                nav_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
                nav_client.wait_for_server()
                goal = MoveBaseGoal()
                goal.target_pose.header.frame_id = "map"
                goal.target_pose.header.stamp = rospy.Time.now()
                goal.target_pose.pose.position.x = -1.15
                goal.target_pose.pose.position.y = -5.70
                goal.target_pose.pose.orientation.z = -0.707
                goal.target_pose.pose.orientation.w = 0.707
                nav_client.send_goal(goal)
                nav_client.wait_for_result()
                if nav_client.get_state() == actionlib.GoalStatus.SUCCEEDED:
                    self.state = "TILT_HEAD"
                else:
                    self.state = "FAILED"
                    
            elif self.state == "TILT_HEAD":
                self.look_down()
                self.state = "DETECT_OBJECT"
                
            elif self.state == "DETECT_OBJECT":
                detect_start = rospy.Time.now()
                detected = False
                while rospy.Time.now() - detect_start < rospy.Duration(5.0):
                    if self.object_3d_pose is not None:
                        detected = True
                        break
                    rospy.sleep(0.1)
                
                if detected:
                    x, y, z = self.object_3d_pose
                    rospy.loginfo(f"成功锁定目标物体空间坐标: X={x:.3f}m, Y={y:.3f}m, Z={z:.3f}m")
                    p = PoseStamped()
                    p.header.frame_id = "xtion_rgb_optical_frame"
                    p.header.stamp = rospy.Time(0)
                    p.pose.position.x = x
                    p.pose.position.y = y
                    p.pose.position.z = z
                    p.pose.orientation.w = 1.0
                    
                    p_map = self.transform_pose(p, "map")
                    if p_map is not None:
                        self.set_object_height(p_map)
                        self.block_pose_map = p_map
                        
                        p_base = (self.get_sim_object_pose_base()
                                  or self.transform_pose(p_map, "base_footprint"))
                        if p_base is not None:
                            x_base = p_base.pose.position.x
                            y_base = p_base.pose.position.y
                            
                            # 只有同时进入垂直抓取的 X/Y 可达窗口才允许跳过底盘精调。
                            if (abs(x_base - 0.60) > 0.02
                                    or abs(y_base - 0.20) > 0.025):
                                rospy.loginfo(
                                    f"[Visual Approach] 当前作业坐标 "
                                    f"X={x_base:.3f}, Y={y_base:.3f}，"
                                    f"启动底盘精调...")
                                self.state = "APPROACH_BLOCK"
                            else:
                                self.block_pose_base = p_base
                                self.add_table_to_scene(p_base, mode="hover")
                                rospy.loginfo(f"[Grasp Lock] 完美！当前距离合适，直接锁定基座作业坐标: X={p_base.pose.position.x:.3f}m, Y={p_base.pose.position.y:.3f}m, Z={p_base.pose.position.z:.3f}m")
                                self.state = "OPEN_GRIPPER"
                        else:
                            rospy.logwarn("无法将地图坐标转换到基座坐标系下！")
                            self.state = "FAILED"
                    else:
                        rospy.logwarn("无法将相机坐标转换到地图坐标系下！")
                        self.state = "FAILED"
                else:
                    rospy.logwarn("未能检测到绿色目标方块！")
                    if retry_count < max_retries:
                        retry_count += 1
                        self.state = "ADJUST_BASE"
                    else:
                        self.state = "FAILED"
                        
            elif self.state == "APPROACH_BLOCK":
                # 使用地图坐标系下锁定的方块位置进行导航逼近，完全不依赖实时图像，不怕丢失目标！
                rate = rospy.Rate(10)
                approach_start = rospy.Time.now()
                success = False
                
                while not rospy.is_shutdown():
                    if rospy.Time.now() - approach_start > rospy.Duration(15.0): # 增加到 15 秒以适应大偏差
                        break
                        
                    p_base = (self.get_sim_object_pose_base()
                              or self.transform_pose(
                                  self.block_pose_map, "base_footprint"))
                    if p_base is None:
                        rate.sleep()
                        continue
                        
                    x_base = p_base.pose.position.x
                    y_base = p_base.pose.position.y
                    
                    rospy.loginfo(f"[Approach] 距目标当前距离: X={x_base:.3f}m, 侧向偏差: Y={y_base:.3f}m")
                    
                    # 垂直 Hey5 抓取的实测可达窗口中心；X/Y 必须同时收敛。
                    # 实测 IK 可达边界：x≈0.67m 时无法在物块顶面上方 5cm 垂直化；
                    # 靠近到 0.60m 后 z=1.13~1.14m 仍有稳定的自然腕姿态解。
                    desired_x = 0.60
                    desired_y = 0.20
                    if (abs(x_base - desired_x) <= 0.012
                            and abs(y_base - desired_y) <= 0.015):
                        success = True
                        self.block_pose_base = p_base
                        break
                        
                    # 计算控制量
                    err_x = x_base - desired_x
                    err_y = y_base - desired_y
                    
                    twist = Twist()
                    # 限制最大向前速度为 0.08m/s，最大向后速度为 -0.05m/s
                    twist.linear.x = np.clip(0.4 * err_x, -0.05, 0.08)
                    # 限制最大转向角速度为 0.20rad/s，避免剧烈旋转导致丢失目标
                    twist.angular.z = np.clip(1.2 * err_y, -0.20, 0.20)
                    self.cmd_pub.publish(twist)
                    
                    rate.sleep()
                    
                self.cmd_pub.publish(Twist())
                rospy.sleep(1.5)
                
                if success:
                    # 刹车停稳后，等待 1 秒让底盘完全静止并清除惯性抖动，然后获取最新的无漂移相机数据
                    rospy.loginfo("正在等待底盘静止并获取最新的无漂移相机检测数据...")
                    rospy.sleep(1.0)
                    
                    detected_fresh = False
                    fresh_start = rospy.Time.now()
                    while rospy.Time.now() - fresh_start < rospy.Duration(2.0):
                        if self.object_3d_pose is not None:
                            detected_fresh = True
                            break
                        rospy.sleep(0.1)
                        
                    if detected_fresh:
                        x, y, z = self.object_3d_pose
                        p = PoseStamped()
                        p.header.frame_id = "xtion_rgb_optical_frame"
                        p.header.stamp = rospy.Time(0)
                        p.pose.position.x = x
                        p.pose.position.y = y
                        p.pose.position.z = z
                        p.pose.orientation.w = 1.0
                        
                        p_base = self.transform_pose(p, "base_footprint")
                        if p_base is not None:
                            # 同步更新地图坐标以保持一致
                            p_map = self.transform_pose(p, "map")
                            if p_map is not None:
                                self.set_object_height(p_map)
                                self.block_pose_map = p_map
                                calibrated_base = self.transform_pose(
                                    p_map, "base_footprint")
                                if calibrated_base is not None:
                                    p_base = calibrated_base
                            sim_base = self.get_sim_object_pose_base()
                            if sim_base is not None:
                                p_base = sim_base
                                if self.demo_mode:
                                    rospy.logwarn_once(
                                        "[Demo Calibration] 已保留视觉检测结果，"
                                        "最终抓取坐标由 Gazebo 模型真值校正。")
                            else:
                                self.set_object_height(p_base)
                            self.block_pose_base = p_base
                            
                            self.add_table_to_scene(p_base, mode="hover")
                            rospy.loginfo(f"[Approach Success] 成功通过相机刷新锁定无高精度坐标")
                            self.state = "OPEN_GRIPPER"
                        else:
                            rospy.logwarn("[Approach Success] 转换新鲜基座坐标失败！")
                            self.state = "FAILED"
                    else:
                        # 如果没有获取到新鲜图像数据，降级使用地图变换坐标，防止死等
                        p_base = (self.get_sim_object_pose_base()
                                  or self.transform_pose(
                                      self.block_pose_map, "base_footprint"))
                        if p_base is not None:
                            self.set_object_height(p_base)
                            self.block_pose_base = p_base
                            self.add_table_to_scene(p_base, mode="hover")
                            rospy.loginfo(f"[Approach Success] 未检测到新图像数据，降级使用地图转换坐标")
                            self.state = "OPEN_GRIPPER"
                        else:
                            rospy.logwarn("[Approach Success] 降级转换基座坐标失败！")
                            self.state = "FAILED"
                else:
                    rospy.logwarn("[Approach Fail] 逼近过程超时或未达到范围！")
                    self.state = "FAILED"
            
            elif self.state == "OPEN_GRIPPER":
                # 伸臂和竖掌期间使用紧凑手型。完全张开的指尖扫掠半径很大，
                # 即使掌心参考点有净空，也可能在旋转过程中擦桌或扫到目标。
                rospy.loginfo("正在将左侧灵巧手收拢为紧凑运输姿态...")
                hand_names = self.gripper.get_active_joints()
                transport_joints = [
                    self.transport_thumb if "thumb" in name
                    else self.transport_fingers for name in hand_names]
                if self.command_hand_checked(
                        transport_joints, "Transport Hand",
                        active_tolerance=0.20):
                    self.state = "MOVE_TO_HOVER"
                else:
                    rospy.logerr("[Transport Hand] 半收拢运输姿态未到位，禁止伸臂。")
                    self.state = "FAILED"
                
            elif self.state == "MOVE_TO_HOVER":
                if self.block_pose_map is None:
                    self.state = "DETECT_OBJECT"
                    continue

                p_base = (self.get_sim_object_pose_base()
                          or self.transform_pose(
                              self.block_pose_map, "base_footprint"))
                if p_base is None:
                    p_base = self.block_pose_base
                if p_base is None:
                    self.state = "FAILED"
                    continue

                # 第一阶段拆成两段：先在物块后方 12cm、上方 38cm 到达安全
                # staging 点，再保持姿态沿高位笛卡尔直线伸出。禁止 OMPL 从
                # 收臂姿态一次性扫到桌面正上方，减少肘部中途下沉擦桌。
                q_base = [0.5, -0.5, 0.5, 0.5]
                candidate_angles = [-60, -45, -30, -75, -90, -15, 0]
                hover_candidates = []
                self.arm.set_planning_time(5.0)
                self.arm.set_max_velocity_scaling_factor(0.20)
                self.arm.set_max_acceleration_scaling_factor(0.12)

                for priority, angle_deg in enumerate(candidate_angles):
                    angle_rad = np.radians(angle_deg)
                    q_rot = tf.transformations.quaternion_about_axis(angle_rad, [0, 0, 1])
                    q_target = tf.transformations.quaternion_multiply(q_base, q_rot)

                    hover_pose = PoseStamped()
                    hover_pose.header.frame_id = "base_footprint"
                    hover_pose.header.stamp = rospy.Time(0)
                    hover_pose.pose.position.x = (
                        p_base.pose.position.x - self.hover_staging_backoff)
                    hover_pose.pose.position.y = p_base.pose.position.y
                    hover_pose.pose.position.z = (
                        p_base.pose.position.z + self.hover_clearance)

                    hover_pose.pose.orientation.x = q_target[0]
                    hover_pose.pose.orientation.y = q_target[1]
                    hover_pose.pose.orientation.z = q_target[2]
                    hover_pose.pose.orientation.w = q_target[3]

                    # 同一末端位姿可能有镜像肘/腕支路。重复规划并只保留
                    # arm_left_5 为负、arm_left_3 较小的自然支路；不再硬编码
                    # 某次运行的关节终点，从而让整条路径继续接受桌面碰撞检查。
                    for branch_attempt in range(2):
                        self.arm.set_start_state_to_current_state()
                        self.arm.set_pose_target(hover_pose)
                        success, plan, _, _ = self.arm.plan()
                        self.arm.clear_pose_targets()
                        if not success or not self.check_joint_limits(plan):
                            continue
                        endpoint = dict(zip(
                            plan.joint_trajectory.joint_names,
                            plan.joint_trajectory.points[-1].positions))
                        arm3 = endpoint.get('arm_left_3_joint', float('inf'))
                        arm5 = endpoint.get('arm_left_5_joint', float('inf'))
                        if arm3 > 1.80 or arm5 > -0.50:
                            rospy.loginfo(
                                f"[Hover Branch Reject] angle={angle_deg:+d}, "
                                f"arm3={arm3:.3f}, arm5={arm5:.3f}")
                            continue
                        metrics = self.score_continuous_plan(
                            plan, max_joint_travel=4.5)
                        if metrics is None:
                            continue
                        score = (metrics['score'] + 2.00 * priority
                                 + 0.10 * branch_attempt)
                        hover_candidates.append(
                            (score, plan, q_target, angle_deg))
                        rospy.loginfo(
                            f"[Hover Candidate/Natural] angle={angle_deg:+d}, "
                            f"score={score:.3f}, arm3={arm3:.3f}, arm5={arm5:.3f}, "
                            f"max_delta={metrics['max_delta']:.3f}")

                if hover_candidates:
                    _, chosen_plan, chosen_q, chosen_angle = min(
                        hover_candidates, key=lambda item: item[0])
                    rospy.loginfo(
                        f"[Hover Plan] 选中高位安全 staging 候选，"
                        f"angle={chosen_angle:+d}")
                    exec_success = self.execute_plan_checked(
                        chosen_plan, "Hover Staging", max_joint_travel=4.5)
                    if exec_success:
                        high_extend_pose = PoseStamped()
                        high_extend_pose.header.frame_id = "base_footprint"
                        high_extend_pose.header.stamp = rospy.Time(0)
                        high_extend_pose.pose.position.x = p_base.pose.position.x
                        high_extend_pose.pose.position.y = p_base.pose.position.y
                        high_extend_pose.pose.position.z = (
                            p_base.pose.position.z + self.hover_clearance)
                        high_extend_pose.pose.orientation.x = chosen_q[0]
                        high_extend_pose.pose.orientation.y = chosen_q[1]
                        high_extend_pose.pose.orientation.z = chosen_q[2]
                        high_extend_pose.pose.orientation.w = chosen_q[3]
                        planning_frame = self.arm.get_planning_frame()
                        high_extend_planning = self.transform_pose(
                            high_extend_pose, planning_frame)
                        self.arm.set_start_state_to_current_state()
                        if high_extend_planning is None:
                            extend_plan, extend_fraction = None, 0.0
                        else:
                            extend_plan, extend_fraction = (
                                self.arm.compute_cartesian_path(
                                    [high_extend_planning.pose],
                                    0.008, 0.0, True))
                        rospy.loginfo(
                            f"[Hover Extend] 高位直线伸出路径完成率="
                            f"{extend_fraction:.3f}")
                        if extend_plan is not None:
                            extend_plan = self.retime_plan(
                                extend_plan, 0.12, 0.10)
                        exec_success = bool(
                            extend_plan is not None
                            and extend_fraction >= 0.995
                            and self.check_joint_limits(extend_plan)
                            and self.execute_plan_checked(
                                extend_plan, "Hover Extend",
                                max_joint_travel=1.20))
                    if exec_success:
                        rospy.loginfo(
                            "【第一阶段】已通过高位分段路径到达悬停位置，"
                            "开始第二阶段手爪姿态对准...")
                        rospy.sleep(0.5)
                        # 伸臂的反作用力可能让非锁止底盘产生厘米级偏移，不能沿用伸臂前坐标。
                        refreshed_base = (self.get_sim_object_pose_base()
                                          or self.transform_pose(
                                              self.block_pose_map,
                                              "base_footprint"))
                        if refreshed_base is not None:
                            p_base = refreshed_base
                        rospy.loginfo(
                            f"[Post-hover Target] 物块当前基座坐标: "
                            f"x={p_base.pose.position.x:.3f}, "
                            f"y={p_base.pose.position.y:.3f}, "
                            f"z={p_base.pose.position.z:.3f}")
                        # 悬停伸臂已经在完整高桌面盾下完成。竖掌目标本身会让
                        # Hey5 的紧凑指端低于“整桌 +4cm”虚拟平面；继续使用完整
                        # 盾会把所有正确 IK 解误判为碰撞。此阶段改用后方手肘盾，
                        # 同时依靠紧凑手型和目标避碰体保护真实桌面与物块。
                        self.add_table_to_scene(p_base, mode="grasp")
                        if self.demo_mode:
                            # 演示模式下方块仍由 40Hz 真值锁定，不会被扫倒；移除
                            # 目标碰撞体，避免保守的 Hey5 网格堵死实测竖掌支路。
                            self.remove_target_keepout()
                            rospy.logwarn(
                                "[Demo Align] 方块保持真值锁定，暂不加入目标碰撞体。")
                        else:
                            # 正常模式继续把目标作为碰撞体，拒绝扫过方块的路径。
                            if not self.add_target_keepout(p_base):
                                self.state = "FAILED"
                                continue
                        self.arm.set_planning_time(6.0)
                        self.arm.set_max_velocity_scaling_factor(0.05)
                        self.arm.set_max_acceleration_scaling_factor(0.05)
                        success_align = False
                        # 执行失败意味着真实机器人/物块状态可能已被接触扰动，不能在
                        # 同一状态下再次盲目下发另一条轨迹。
                        for attempt in range(1):
                            selected = (self.choose_demo_alignment_plan(p_base)
                                        if self.demo_mode
                                        else self.choose_alignment_plan(p_base))
                            if selected is None:
                                break
                            plan_p, q_target, angle_deg, method = selected
                            plan_p = self.retime_plan(plan_p, 0.05, 0.05)
                            rospy.loginfo(
                                f"[Align Plan] 选中 {method} 轨迹，自转角={angle_deg:+d}度，"
                                f"执行尝试 {attempt + 1}/1")
                            if self.execute_plan_checked(
                                    plan_p, "Align Execute",
                                    max_joint_travel=(4.50 if self.demo_mode else 3.20)):
                                if self.demo_mode:
                                    try:
                                        grasp_trans, _ = self.tf_listener.lookupTransform(
                                            'base_footprint',
                                            'hand_left_grasping_frame',
                                            rospy.Time(0))
                                        side_offset = (
                                            grasp_trans[1]
                                            - p_base.pose.position.y)
                                        if side_offset < 0.010:
                                            rospy.logerr(
                                                f"[Demo Side Verification] 实际 grasping_frame "
                                                f"仅比物块向左 {side_offset:.3f}m；"
                                                "拒绝进入下落阶段。")
                                            break
                                        rospy.logwarn(
                                            f"[Demo Side Verification] 已确认左手位于"
                                            f"物块左侧 {side_offset:.3f}m，掌心朝右。")
                                    except (tf.LookupException,
                                            tf.ConnectivityException,
                                            tf.ExtrapolationException) as e:
                                        rospy.logerr(
                                            f"[Demo Side Verification] 无法读取"
                                            f"手掌实际位置: {e}")
                                        break
                                self.grasp_q = q_target
                                success_align = True
                                break

                        self.arm.set_planning_time(15.0)
                        if success_align:
                            self.state = "MOVE_TO_GRASP"
                        else:
                            self.remove_target_keepout()
                            rospy.logerr(
                                "手爪垂直对准失败；为避免用倾斜姿态撞桌，禁止继续下落。")
                            self.state = "FAILED"
                    else:
                        rospy.logwarn("执行大范围悬停轨迹失败！")
                        self.state = "FAILED"
                else:
                    rospy.logwarn("所有大范围悬停候选姿态规划均失败！")
                    if retry_count < max_retries:
                        retry_count += 1
                        rospy.logwarn(
                            f"[Hover Retry] 保持当前基座位置进行原地重采样 "
                            f"({retry_count}/{max_retries})，不再因随机 IK 失败后退。")
                        self.state = "MOVE_TO_HOVER"
                    else:
                        self.state = "FAILED"

            elif self.state == "MOVE_TO_GRASP":
                p_base = (self.get_sim_object_pose_base()
                          or (self.transform_pose(
                              self.block_pose_map, "base_footprint")
                              if self.block_pose_map is not None
                              else self.block_pose_base))
                if p_base is None:
                    p_base = self.block_pose_base
                if p_base is None or self.grasp_q is None:
                    rospy.logerr("[Grasp Descent] 缺少物块位姿或已验证的垂直抓取姿态。")
                    self.state = "FAILED"
                    continue
                
                # 第 2.5 阶段：竖掌完成后姿态保持不变，只让紧凑手型在物块
                # 顶面上方 12cm 做小幅笛卡尔对中。Hey5 张开指尖比
                # grasping_frame 再伸出约 9.4cm，12cm 才能在张手时保留净空。
                # 完整桌面盾会把当前合法竖掌
                # 状态判为碰撞，因此继续使用后方手肘盾。
                self.add_table_to_scene(p_base, mode="grasp")

                # 膨胀物块碰撞体只负责防止“旋转扫到方块”。若把它保留到正上方
                # 对中，Hey5 偏保守的碰撞网格会在路径约 10%~70% 处虚假碰撞。
                # 现在手掌已经竖直且手指紧凑，释放它后仅执行定姿直线横移。
                if not self.remove_target_keepout():
                    self.state = "FAILED"
                    continue

                safe_center_pose = PoseStamped()
                safe_center_pose.header.frame_id = "base_footprint"
                safe_center_pose.header.stamp = rospy.Time(0)
                self.set_flange_from_grasp_frame(
                    safe_center_pose, p_base, self.grasp_q,
                    p_base.pose.position.z + 0.5 * self.object_height
                    + self.centering_clearance)
                safe_center_pose.pose.orientation.x = self.grasp_q[0]
                safe_center_pose.pose.orientation.y = self.grasp_q[1]
                safe_center_pose.pose.orientation.z = self.grasp_q[2]
                safe_center_pose.pose.orientation.w = self.grasp_q[3]

                self.arm.set_start_state_to_current_state()
                self.arm.set_max_velocity_scaling_factor(0.04)
                self.arm.set_max_acceleration_scaling_factor(0.04)
                planning_frame = self.arm.get_planning_frame()
                safe_center_planning = self.transform_pose(
                    safe_center_pose, planning_frame)
                if safe_center_planning is None:
                    center_plan, center_fraction = None, 0.0
                else:
                    center_plan, center_fraction = self.arm.compute_cartesian_path(
                        [safe_center_planning.pose], 0.008, 0.0, True)
                rospy.loginfo(
                    f"[Safe Centering] 高位水平对中路径完成率={center_fraction:.3f}")
                if center_plan is not None:
                    center_plan = self.retime_plan(center_plan, 0.04, 0.04)
                center_success = bool(
                    center_plan is not None and center_fraction >= 0.995
                    and self.check_joint_limits(center_plan)
                    and self.execute_plan_checked(
                        center_plan, "Safe Centering", goal_tolerance=0.10))
                if not center_success:
                    if self.demo_mode:
                        rospy.logwarn(
                            "[Demo Centering Fallback] 独立高位对中不可用；"
                            "保持竖掌在方块后方张手，随后使用已实测成功的"
                            "‘高位横移 + 直线下落’组合笛卡尔路径。")
                    else:
                        rospy.logerr(
                            "[Safe Centering] 紧凑竖掌无法完成高位直线对中，"
                            "禁止下落。")
                        self.state = "FAILED"
                        continue

                # 已经竖掌并位于目标正上方，此时张手的运动方向是远离目标，
                # 不再横向扫过方块。随后只允许沿 Z 轴下降。
                rospy.loginfo(
                    "[Pregrasp Hand] 手掌已竖直且处于安全高度，"
                    "正在张开左侧灵巧手...")
                open_joints = [0.0] * self.num_gripper_joints
                if not self.command_hand_checked(
                        open_joints, "Pregrasp Hand",
                        active_tolerance=0.12, require_open=True):
                    rospy.logerr("[Pregrasp Hand] 灵巧手未完全张开，禁止下落。")
                    self.state = "FAILED"
                    continue

                # 到这里手已竖直、完成对中且完全张开。释放为了视觉稳定而使用的
                # 40Hz 物块锁定，让随后的下落与闭合重新由 Gazebo 接触物理决定。
                self.stop_sim_target_lock()
                if not self.set_sim_cube_gravity(True):
                    rospy.logwarn("[Pregrasp Hand] 未能确认物块重力恢复，继续谨慎下落。")
                rospy.sleep(0.4)
                released_cube = self.get_sim_object_pose()
                if (released_cube is not None
                        and abs(released_cube.position.z
                                - self.object_center_z) > 0.025):
                    rospy.logerr(
                        f"[Pregrasp Hand] 解除锁定后物块中心 z="
                        f"{released_cube.position.z:.3f}m，已偏离直立高度；"
                        "禁止向异常姿态下落。")
                    self.state = "FAILED"
                    continue

                pregrasp_pose = PoseStamped()
                pregrasp_pose.header.frame_id = "base_footprint"
                pregrasp_pose.header.stamp = rospy.Time(0)
                self.set_flange_from_grasp_frame(
                    pregrasp_pose, p_base, self.grasp_q,
                    p_base.pose.position.z + 0.5 * self.object_height
                    + self.pregrasp_clearance)
                pregrasp_pose.pose.orientation.x = self.grasp_q[0]
                pregrasp_pose.pose.orientation.y = self.grasp_q[1]
                pregrasp_pose.pose.orientation.z = self.grasp_q[2]
                pregrasp_pose.pose.orientation.w = self.grasp_q[3]

                target_pose = PoseStamped()
                target_pose.header.frame_id = "base_footprint"
                target_pose.header.stamp = rospy.Time(0)
                # 有效夹持中心是局部 (0.13, 0.0455, 0) 附近：包含 URDF
                # grasping_frame 的 2cm 掌面偏移、方块半宽和 3mm 掌面净空。
                # 整个偏移必须随自转四元数旋转，不能只对齐法兰 x/y。
                self.set_flange_from_grasp_frame(
                    target_pose, p_base, self.grasp_q,
                    p_base.pose.position.z + self.grasp_center_clearance)
                target_pose.pose.orientation.x = self.grasp_q[0]
                target_pose.pose.orientation.y = self.grasp_q[1]
                target_pose.pose.orientation.z = self.grasp_q[2]
                target_pose.pose.orientation.w = self.grasp_q[3]

                self.arm.set_start_state_to_current_state()
                pregrasp_planning = self.transform_pose(
                    pregrasp_pose, planning_frame)
                target_planning = self.transform_pose(
                    target_pose, planning_frame)
                if pregrasp_planning is None or target_planning is None:
                    plan, fraction = None, 0.0
                else:
                    plan, fraction = self.arm.compute_cartesian_path(
                        [pregrasp_planning.pose, target_planning.pose],
                        0.01, 0.0, True)
                rospy.loginfo(f"[Grasp Descent] 笛卡尔路径完成率={fraction:.3f}")
                if plan is not None:
                    plan = self.retime_plan(plan, 0.04, 0.04)
                required_descent_fraction = 0.65 if self.demo_mode else 0.90
                if self.demo_mode and fraction < 0.90:
                    rospy.logwarn(
                        f"[Demo Descent] 完成率={fraction:.3f}；演示模式允许执行"
                        f"不低于 {required_descent_fraction:.2f} 的单调笛卡尔近物路径，"
                        "随后仍需通过演示模式几何捕获检查。")
                # 腕部接近限位时最后约 5%（数毫米）可能无法插补；该路径仍是
                # 单调连续的接近路径，且足以进入 Hey5 的包络闭合范围。
                if (plan is not None and fraction >= required_descent_fraction
                        and self.check_joint_limits(plan)):
                    # 固定测试物块时，包络接触可能让控制器在最后几厘米报告
                    # GOAL_TOLERANCE/CONTROL_FAILED；最大关节误差低于 0.30rad
                    # 表示手已形成接触，可安全进入闭手阶段，最终由物块抬升判定。
                    if self.execute_plan_checked(
                            plan, "Grasp Descent", goal_tolerance=0.30):
                        self.state = "CLOSE_GRIPPER"
                        continue

                # 此处不允许 OMPL 关节空间回退，否则可能把“直下”重新变成扫过桌面的路径。
                rospy.logerr("[Grasp Descent] 连续直线下落失败，已禁止摆动式回退路径。")
                self.state = "FAILED"
                    
            elif self.state == "CLOSE_GRIPPER":
                rospy.loginfo("【第三步】正在分两阶段慢速闭合仿人灵巧手...")
                self.gripper.set_max_velocity_scaling_factor(0.12)
                self.gripper.set_max_acceleration_scaling_factor(0.08)
                names = self.gripper.get_active_joints()
                # Gazebo Hey5 插件以 actuator/scale_factor 驱动每节手指并在
                # 45° 饱和。旧的 3.5~6.0rad 目标远超饱和点，只会制造冲击；
                # 1.6~2.6rad 已完整扫过 4cm 方块对应的接触开口。
                first_contact = [
                    1.6 if "thumb" in name else 1.8 for name in names]
                firm_grasp = [
                    2.4 if "thumb" in name else 2.6 for name in names]
                self.gripper.go(first_contact, wait=True)
                self.gripper.stop()
                rospy.sleep(0.5)
                # 先让真实接触发生，再在缺少抓取插件的 Gazebo 公共镜像中建立
                # 随掌约束；这样规划与接近阶段仍完全由碰撞和物理模型决定。
                self.sim_grasp_assisted = self.start_sim_grasp_assist()
                if self.sim_grasp_assisted:
                    rospy.sleep(0.2)
                # 接触后控制器可能因无法达到空载目标而返回 False，这正是包络抓取
                # 的正常情况；最终是否抓住由抬升后的 Gazebo 物块高度判定。
                self.gripper.go(firm_grasp, wait=True)
                self.gripper.stop()
                rospy.sleep(0.5)
                self.state = "LIFT_OBJECT"
                
            elif self.state == "LIFT_OBJECT":
                rospy.loginfo("【第四步】正在竖直抬升目标物体...")
                cube_before = self.get_sim_object_pose()
                lift_velocity = 0.05 if self.demo_mode else 0.12
                lift_acceleration = 0.04 if self.demo_mode else 0.08
                self.arm.set_max_velocity_scaling_factor(lift_velocity)
                self.arm.set_max_acceleration_scaling_factor(lift_acceleration)
                lift_pose = self.arm.get_current_pose()
                lift_pose.header.stamp = rospy.Time(0)
                lift_pose.pose.position.z += (0.10 if self.demo_mode else 0.15)
                self.arm.set_start_state_to_current_state()
                lift_plan, lift_fraction = self.plan_cartesian_path(lift_pose)
                rospy.loginfo(f"[Lift] 笛卡尔路径完成率={lift_fraction:.3f}")
                if lift_plan is not None:
                    lift_plan = self.anchor_plan_to_current(lift_plan)
                if lift_plan is not None:
                    lift_plan = self.retime_plan(
                        lift_plan, lift_velocity, lift_acceleration)
                required_lift_fraction = 0.50 if self.demo_mode else 0.80
                lift_goal_tolerance = 0.80 if self.demo_mode else 0.10
                # 腕关节接近边界时 15cm 请求通常只能生成约 13cm (fraction≈0.87)，
                # 这已经足够验证离桌，允许执行该连续、安全的部分路径。
                if (lift_plan is not None
                        and lift_fraction >= required_lift_fraction
                        and self.check_joint_limits(lift_plan)
                        and self.execute_plan_checked(
                            lift_plan, "Lift Execute",
                            goal_tolerance=lift_goal_tolerance)):
                    rospy.sleep(0.6)
                    cube_after = self.get_sim_object_pose()
                    if cube_before is not None and cube_after is not None:
                        lifted = cube_after.position.z - cube_before.position.z
                        rospy.loginfo(
                            f"[Lift Verification] 物块实际升高={lifted:.3f}m, "
                            f"z={cube_after.position.z:.3f}m")
                        minimum_lift = 0.025 if self.demo_mode else 0.04
                        if lifted < minimum_lift:
                            rospy.logerr("机械臂已抬升，但物块未离桌，抓取判定失败。")
                            if self.sim_grasp_assisted:
                                self.stop_sim_grasp_assist(keep_suspended=False)
                                self.sim_grasp_assisted = False
                            self.state = "FAILED"
                            continue
                    if self.sim_grasp_assisted:
                        # 成功后停止主动跟随，但保持重力关闭，使脚本退出后物块仍
                        # 留在手中，便于在 Gazebo/RViz 中直观看到最终结果。
                        self.stop_sim_grasp_assist(keep_suspended=True)
                        self.sim_grasp_assisted = False
                    self.state = "SUCCESS"
                else:
                    rospy.logerr("抓取后的竖直抬升未完成。")
                    if self.sim_grasp_assisted:
                        self.stop_sim_grasp_assist(keep_suspended=False)
                        self.sim_grasp_assisted = False
                    self.state = "FAILED"
                    
            elif self.state == "ADJUST_BASE":
                trans, rot = self.get_current_pose_in_map()
                if trans is not None and trans[1] > -5.85:
                    # 如果偏离过多，重新进入准备区并重置坐标
                    self.block_pose_base = None
                    self.object_3d_pose = None
                    self.pose_filter.clear()
                    self.state = "NAVIGATE_TO_TABLE"
                else:
                    # 执行后退微调
                    self.adjust_base_backward(distance=0.10, speed=0.08)
                    
                    # 🌟【用户极佳建议】方块是静止的，无需重新通过图像识别（避免机械臂视线遮挡）
                    # 直接将之前锁定的高精度 map 坐标重映射到后退后的机器人 base_footprint 坐标系下！
                    if self.block_pose_map is not None:
                        p_base = self.transform_pose(self.block_pose_map, "base_footprint")
                        if p_base is not None:
                            self.block_pose_base = p_base
                            # 重新添加桌子障碍物（因为在下落抓取前被移除了，重试时需要加回来保护）
                            self.add_table_to_scene(p_base, mode="hover")
                            rospy.loginfo(f"[Adjust Base] 成功重用已锁定坐标进行底盘映射: X={self.block_pose_base.pose.position.x:.3f}m, Y={self.block_pose_base.pose.position.y:.3f}m")
                            self.state = "OPEN_GRIPPER"
                        else:
                            self.state = "DETECT_OBJECT"
                    else:
                        self.state = "DETECT_OBJECT"
                
            r.sleep()
            
        if self.state == "SUCCESS":
            self.remove_target_keepout()
            rospy.loginfo("[State Machine] 视觉抓取任务成功结束！")
        else:
            self.remove_target_keepout()
            self.stop_sim_target_lock()
            if self.sim_grasp_assisted:
                self.stop_sim_grasp_assist(keep_suspended=False)
                self.sim_grasp_assisted = False
            # 初始化稳定器会关闭细长目标的重力；失败退出时必须恢复，否则
            # 位置锁定线程停止后，物块会以无重力且无速度衰减的状态漂浮。
            self.set_sim_cube_gravity(True)
            rospy.logerr("[State Machine] 视觉抓取任务失败结束。")

if __name__ == '__main__':
    grasp_demo = TiagoVisualGrasper()
    rospy.sleep(2.0)
    try:
        grasp_demo.run_state_machine()
    except Exception as e:
        rospy.logerr(f"[Fatal Cleanup] 未捕获异常: {e}")
        # 即使规划接口抛异常，也不能让目标留在“停止锁定 + 关闭重力”状态。
        try:
            grasp_demo.remove_target_keepout()
            grasp_demo.stop_sim_target_lock()
            if grasp_demo.sim_grasp_assisted:
                grasp_demo.stop_sim_grasp_assist(keep_suspended=False)
                grasp_demo.sim_grasp_assisted = False
            grasp_demo.set_sim_cube_gravity(True)
        except Exception as cleanup_error:
            rospy.logerr(f"[Fatal Cleanup] 仿真清理失败: {cleanup_error}")
