#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from gazebo_msgs.srv import SetModelState, SetModelConfiguration
from gazebo_msgs.msg import ModelState
from geometry_msgs.msg import PoseWithCovarianceStamped

def reset_simulation():
    rospy.init_node('reset_simulation_node')
    
    # 1. 重置关节状态为安全初始位置 (Home Pose)，彻底避免 START_STATE_IN_COLLISION 错误
    rospy.loginfo("Waiting for gazebo set_model_configuration service...")
    rospy.wait_for_service('/gazebo/set_model_configuration')
    set_model_config = rospy.ServiceProxy('/gazebo/set_model_configuration', SetModelConfiguration)
    
    rospy.loginfo("Resetting robot joint states to home configuration...")
    try:
        set_model_config(
            model_name='tiago_dual',
            urdf_param_name='robot_description',
            joint_names=[
                'torso_lift_joint',
                'arm_left_1_joint',
                'arm_left_2_joint',
                'arm_left_3_joint',
                'arm_left_4_joint',
                'arm_left_5_joint',
                'arm_left_6_joint',
                'arm_left_7_joint',
                'hand_left_index_joint',
                'hand_left_mrl_joint',
                'hand_left_thumb_joint'
            ],
            joint_positions=[0.15, -1.1, 1.4679, 2.714, 1.7095, -1.5708, 1.37, 0.0, 0.0, 0.0, 0.0]
        )
        rospy.loginfo("Joint states reset successfully!")
    except Exception as e:
        rospy.logwarn(f"Failed to reset joint states: {e}")
    
    # 2. 传送机器人到对准起点 (x=-1.32, y=-6.10, yaw=-1.57)
    rospy.loginfo("Waiting for gazebo set_model_state service...")
    rospy.wait_for_service('/gazebo/set_model_state')
    set_model_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
    
    rospy.loginfo("Teleporting robot to start position...")
    robot = ModelState()
    robot.model_name = 'tiago_dual'
    robot.pose.position.x = -1.32
    robot.pose.position.y = -6.10
    robot.pose.position.z = 0.0
    robot.pose.orientation.z = -0.707
    robot.pose.orientation.w = 0.707
    robot.reference_frame = 'world'
    set_model_state(robot)
    
    # 3. 重置并传送 table_0 回到其原始仿真位置，防止其被机器人撞开后导致方块掉落到地上
    rospy.loginfo("Teleporting table_0 back to its original position...")
    table = ModelState()
    table.model_name = 'table_0'
    table.pose.position.x = -1.0
    table.pose.position.y = -7.0
    table.pose.position.z = -0.1
    table.pose.orientation.x = 0.0
    table.pose.orientation.y = 0.0
    table.pose.orientation.z = 0.0
    table.pose.orientation.w = 1.0
    table.reference_frame = 'world'
    try:
        set_model_state(table)
    except Exception as e:
        rospy.logwarn(f"Failed to reset table_0: {e}")
        
    # 4. 传送绿色立方体回到桌面上表面初始位置 (x=-1.118, y=-6.778, z=0.99)
    rospy.loginfo("Teleporting target cube to the desk surface...")
    cube = ModelState()
    cube.model_name = 'my_target_cube'
    cube.pose.position.x = -1.118
    cube.pose.position.y = -6.778
    cube.pose.position.z = 0.99
    cube.pose.orientation.x = 0.0
    cube.pose.orientation.y = 0.0
    cube.pose.orientation.z = 0.0
    cube.pose.orientation.w = 1.0
    cube.reference_frame = 'world'
    set_model_state(cube)
    
    # 5. 初始化 AMCL 定位到相同起点，消除定位偏差
    rospy.loginfo("Resetting AMCL localization...")
    amcl_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1)
    rospy.sleep(1.0)
    
    init_pose = PoseWithCovarianceStamped()
    init_pose.header.frame_id = 'map'
    init_pose.header.stamp = rospy.Time.now()
    init_pose.pose.pose.position.x = -1.32
    init_pose.pose.pose.position.y = -6.10
    init_pose.pose.pose.orientation.z = -0.707
    init_pose.pose.pose.orientation.w = 0.707
    init_pose.pose.covariance = [0.25] + [0.0]*34 + [0.06]
    amcl_pub.publish(init_pose)
    
    rospy.loginfo("Simulation reset completed successfully!")

if __name__ == '__main__':
    reset_simulation()
