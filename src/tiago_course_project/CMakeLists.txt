cmake_minimum_required(VERSION 3.0.2)
project(tiago_course_project)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS
  scripts/tiago_mapping_warmup.py
  scripts/save_tiago_map.py
  scripts/tiago_visual_grasp.py
  scripts/tiago_gripper_grasp.py
  scripts/tiago_gripper_transport.py
  scripts/tiago_aruco_follow.py
  scripts/aruco_moving_target.py
  scripts/teleop_cart.py
  scripts/reset_robot.py
  scripts/reset_simulation.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config models
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
