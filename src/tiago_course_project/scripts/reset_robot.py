#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from geometry_msgs.msg import PoseWithCovarianceStamped
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
import actionlib

def reset_and_navigate():
    rospy.init_node('reset_robot_node')
    
    rospy.loginfo("Waiting for gazebo set_model_state service...")
    rospy.wait_for_service('/gazebo/set_model_state')
    set_model_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
    
    # 1. 重置 tiago_dual 位置
    rospy.loginfo("Resetting robot model pose in Gazebo...")
    robot_state = ModelState()
    robot_state.model_name = 'tiago_dual'
    robot_state.pose.position.x = 0.0
    robot_state.pose.position.y = 0.0
    robot_state.pose.position.z = 0.0
    robot_state.pose.orientation.x = 0.0
    robot_state.pose.orientation.y = 0.0
    robot_state.pose.orientation.z = 0.0
    robot_state.pose.orientation.w = 1.0
    robot_state.reference_frame = 'world'
    set_model_state(robot_state)
    
    # 2. 重置目标物体位置
    rospy.loginfo("Resetting my_target_cube pose in Gazebo...")
    cube_state = ModelState()
    cube_state.model_name = 'my_target_cube'
    cube_state.pose.position.x = -1.118
    cube_state.pose.position.y = -6.778
    cube_state.pose.position.z = 0.99
    cube_state.pose.orientation.x = 0.0
    cube_state.pose.orientation.y = 0.0
    cube_state.pose.orientation.z = 0.0
    cube_state.pose.orientation.w = 1.0
    cube_state.reference_frame = 'world'
    try:
        set_model_state(cube_state)
    except Exception as e:
        rospy.logwarn(f"Failed to reset cube: {e} (might not be spawned yet)")
        
    # 3. 发布 /initialpose 重置 AMCL
    rospy.loginfo("Initializing AMCL pose...")
    initialpose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1)
    rospy.sleep(1.0)
    
    init_pose = PoseWithCovarianceStamped()
    init_pose.header.frame_id = 'map'
    init_pose.header.stamp = rospy.Time.now()
    init_pose.pose.pose.position.x = 0.0
    init_pose.pose.pose.position.y = 0.0
    init_pose.pose.pose.position.z = 0.0
    init_pose.pose.pose.orientation.w = 1.0
    init_pose.pose.covariance = [0.25, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.25, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.06853891945200942]
    
    initialpose_pub.publish(init_pose)
    rospy.loginfo("AMCL initialization pose published. Waiting 3 seconds for stabilization...")
    rospy.sleep(3.0)
    
    # 4. 发送导航目标点重新对准桌子
    rospy.loginfo("Sending navigation goal to target table position (x=-1.25, y=-6.10, yaw=-1.57)...")
    nav_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    nav_client.wait_for_server()
    
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = 'map'
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = -1.25
    goal.target_pose.pose.position.y = -6.10
    goal.target_pose.pose.orientation.z = -0.707
    goal.target_pose.pose.orientation.w = 0.707
    
    nav_client.send_goal(goal)
    nav_client.wait_for_result()
    
    if nav_client.get_state() == actionlib.GoalStatus.SUCCEEDED:
        rospy.loginfo("Robot successfully reset and navigated to table!")
    else:
        rospy.logerr("Robot failed to navigate to table after reset.")

if __name__ == '__main__':
    reset_and_navigate()
