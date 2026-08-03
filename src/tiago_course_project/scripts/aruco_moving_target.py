#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Move the Task-3 ArUco cart into the living room and around it once.

The route is intentionally independent of the robot.  The follower only sees the
marker pose; it is never given these waypoints.  The cart first follows a cubic
entry curve and then completes one rounded-rectangle lap in the obstacle-free
middle of ``small_office``.
"""

import bisect
import math
import time

import rospy
from gazebo_msgs.msg import ModelState, ModelStates
from std_msgs.msg import Empty


class MovingTarget:
    def __init__(self):
        rospy.init_node("aruco_moving_target")
        
        self.model_name = rospy.get_param("~model_name", "task3_follow_cart")
        self.pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=1)
        self.finished_pub = rospy.Publisher(
            "/task3/target_finished", Empty, queue_size=1, latch=True)
        self.sub = rospy.Subscriber("/task3/start_target", Empty, self.start_callback, queue_size=1)
        self.model_states_sub = rospy.Subscriber(
            "/gazebo/model_states", ModelStates,
            self.model_states_callback, queue_size=1)
        
        self.started = False
        self.start_time_wall = None
        self.last_motion_wall = None
        self.travel = 0.0
        self.finished = False
        self.rate = rospy.Rate(30)
        
        # Initial state
        self.init_x = float(rospy.get_param("~initial_x", 2.0))
        self.init_y = float(rospy.get_param("~initial_y", -1.2))
        self.init_z = float(rospy.get_param("~initial_z", 0.0))
        self.path_speed = float(rospy.get_param("~path_speed", 0.10))
        self.robot_model = rospy.get_param("~robot_model", "tiago_dual")
        self.max_beacon_yaw_rate = float(
            rospy.get_param("~max_beacon_yaw_rate", 0.55))
        self.near_hold_distance = float(
            rospy.get_param("~near_hold_distance", 1.00))
        self.far_hold_distance = float(
            rospy.get_param("~far_hold_distance", 1.48))
        self.robot_xy = None
        self.current_yaw = math.pi
        self.last_yaw_wall = time.monotonic()

        self.path = self.build_living_room_path()
        self.path_distances = [0.0]
        for index in range(1, len(self.path)):
            x0, y0 = self.path[index - 1]
            x1, y1 = self.path[index]
            self.path_distances.append(
                self.path_distances[-1] + math.hypot(x1 - x0, y1 - y0))
        self.path_length = self.path_distances[-1]
        self.expected_duration = self.path_length / max(self.path_speed, 1e-4)
        
        rospy.loginfo(
            "[Moving Target] Living-room route ready: %.2fm, expected %.1fs at %.3fm/s. "
            "Waiting for /task3/start_target...",
            self.path_length, self.expected_duration, self.path_speed)

    @staticmethod
    def _append_line(points, start, end, spacing=0.025):
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        count = max(2, int(math.ceil(length / spacing)))
        for index in range(1, count + 1):
            ratio = float(index) / count
            points.append((
                start[0] + ratio * (end[0] - start[0]),
                start[1] + ratio * (end[1] - start[1])))

    @staticmethod
    def _append_arc(points, center, radius, start_angle, end_angle,
                    angular_step=math.radians(3.0)):
        span = end_angle - start_angle
        count = max(2, int(math.ceil(abs(span) / angular_step)))
        for index in range(1, count + 1):
            angle = start_angle + span * float(index) / count
            points.append((
                center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle)))

    def build_living_room_path(self):
        """Return dense samples for one clockwise lap around the three hallway tables.

        The cart starts at (1.5, 0.0), performs a smooth 2.0m radius arc through the doorway center
        aligned with Y = -2.0 at the wall X = -0.5, and then performs a smooth clockwise loop
        around the three desks.
        """
        points = [(self.init_x, self.init_y)]

        # 1. Smooth 2.0m radius entry arc from (1.5, 0.0) to (-0.5, -2.0)
        # Center is (-0.5, 0.0), going clockwise from 0 to -pi/2
        self._append_arc(points, (-0.5, 0.0), 2.0, 0.0, -math.pi / 2.0)

        # 2. Transition line to enter the east corridor path at X = -0.2
        self._append_line(points, (-0.5, -2.0), (-0.2, -2.5))

        # 3. Start the clockwise loop around the three tables
        radius = 0.30

        # A. Go south along the east side: (-0.2, -2.5) to (-0.2, -9.9)
        self._append_line(points, (-0.2, -2.5), (-0.2, -9.9))

        # B. South-East corner arc: center (-0.5, -9.9), radius 0.30, from 0 to -pi/2 (clockwise)
        self._append_arc(points, (-0.5, -9.9), radius, 0.0, -math.pi / 2.0)

        # C. Go west along the south side: (-0.5, -10.2) to (-1.7, -10.2)
        self._append_line(points, (-0.5, -10.2), (-1.7, -10.2))

        # D. South-West corner arc: center (-1.7, -9.9), radius 0.30, from -pi/2 to -pi (clockwise)
        self._append_arc(points, (-1.7, -9.9), radius, -math.pi / 2.0, -math.pi)

        # E. Go north along the west side: (-2.0, -9.9) to (-2.0, -4.5)
        self._append_line(points, (-2.0, -9.9), (-2.0, -4.5))

        # F. North-West corner arc: center (-1.7, -4.5), radius 0.30, from -pi to -1.5*pi (clockwise)
        self._append_arc(points, (-1.7, -4.5), radius, -math.pi, -1.5 * math.pi)

        # G. Go east along the north side: (-1.7, -4.2) to (-0.5, -4.2)
        self._append_line(points, (-1.7, -4.2), (-0.5, -4.2))

        # H. North-East corner arc: center (-0.5, -4.5), radius 0.30, from pi/2 to 0 (clockwise)
        self._append_arc(points, (-0.5, -4.5), radius, math.pi / 2.0, 0.0)

        # I. Go south along the east side to complete the loop: (-0.2, -4.5) to (-0.2, -2.5)
        self._append_line(points, (-0.2, -4.5), (-0.2, -2.5))

        return points

    def sample_path(self, travel):
        """Interpolate position and backwards-facing marker yaw by arc length."""
        travel = max(0.0, min(travel, self.path_length))
        index = bisect.bisect_right(self.path_distances, travel)
        index = max(1, min(index, len(self.path) - 1))
        d0 = self.path_distances[index - 1]
        d1 = self.path_distances[index]
        ratio = 0.0 if d1 <= d0 else (travel - d0) / (d1 - d0)
        x0, y0 = self.path[index - 1]
        x1, y1 = self.path[index]
        x = x0 + ratio * (x1 - x0)
        y = y0 + ratio * (y1 - y0)
        tangent_yaw = math.atan2(y1 - y0, x1 - x0)
        marker_yaw = tangent_yaw + math.pi
        return x, y, marker_yaw

    def start_callback(self, msg):
        if not self.started:
            self.started = True
            # A wall clock is immune to /clock starting at zero and then
            # jumping forward when Gazebo finishes initialization.
            self.start_time_wall = time.monotonic()
            self.last_motion_wall = self.start_time_wall
            rospy.loginfo("[Moving Target] Start signal received! Beginning trajectory...")

    def model_states_callback(self, msg):
        try:
            index = msg.name.index(self.robot_model)
        except ValueError:
            return
        pose = msg.pose[index]
        self.robot_xy = (pose.position.x, pose.position.y)

    @staticmethod
    def _shortest_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def beacon_yaw_towards_robot(self, cart_x, cart_y, fallback_yaw):
        """Smoothly point the single marker face towards TIAGo.

        Only the beacon/cart orientation uses the robot position.  Cartesian
        path progress remains open-loop and independent of the follower.
        """
        now = time.monotonic()
        dt = max(0.0, min(now - self.last_yaw_wall, 0.10))
        self.last_yaw_wall = now
        if self.robot_xy is None:
            desired = fallback_yaw
        else:
            desired = math.atan2(
                self.robot_xy[1] - cart_y,
                self.robot_xy[0] - cart_x)
        error = self._shortest_angle(desired - self.current_yaw)
        max_step = self.max_beacon_yaw_rate * dt
        self.current_yaw += max(-max_step, min(max_step, error))
        return self.current_yaw

    def formation_speed_scale(self, cart_x, cart_y):
        """Slow the leader if the visual following formation stretches/compresses."""
        if self.robot_xy is None:
            return 0.0, float("nan")
        separation = math.hypot(
            self.robot_xy[0] - cart_x,
            self.robot_xy[1] - cart_y)
        if separation <= self.near_hold_distance:
            return 0.0, separation
        if separation < self.near_hold_distance + 0.12:
            return ((separation - self.near_hold_distance) / 0.12,
                    separation)
        if separation >= self.far_hold_distance:
            return 0.0, separation
        if separation > self.far_hold_distance - 0.18:
            return ((self.far_hold_distance - separation) / 0.18,
                    separation)
        return 1.0, separation

    def run(self):
        while not rospy.is_shutdown():
            if not self.started:
                x = self.init_x
                y = self.init_y
                yaw = math.pi
            else:
                now = time.monotonic()
                elapsed = now - self.start_time_wall
                dt = max(0.0, min(now - self.last_motion_wall, 0.10))
                self.last_motion_wall = now
                current_x, current_y, _ = self.sample_path(self.travel)
                speed_scale, separation = self.formation_speed_scale(
                    current_x, current_y)
                self.travel = min(
                    self.travel + self.path_speed * speed_scale * dt,
                    self.path_length)
                x, y, tangent_marker_yaw = self.sample_path(self.travel)
                yaw = self.beacon_yaw_towards_robot(
                    x, y, tangent_marker_yaw)
                if speed_scale < 0.05 and not self.finished:
                    rospy.loginfo_throttle(
                        2.0,
                        "[Moving Target] Formation hold: robot distance=%.2fm; "
                        "waiting before route progress.", separation)
                if self.travel >= self.path_length and not self.finished:
                    self.finished = True
                    self.finished_pub.publish(Empty())
                    rospy.logwarn(
                        "[Moving Target] Entry and one living-room lap completed "
                        "in %.1fs. Holding final pose.", elapsed)
            
            if not self.started:
                yaw = self.beacon_yaw_towards_robot(x, y, yaw)

            # Simple Euler to Quaternion conversion
            qz = math.sin(yaw / 2.0)
            qw = math.cos(yaw / 2.0)
            
            state_msg = ModelState()
            state_msg.model_name = self.model_name
            state_msg.pose.position.x = x
            state_msg.pose.position.y = y
            state_msg.pose.position.z = self.init_z
            state_msg.pose.orientation.x = 0.0
            state_msg.pose.orientation.y = 0.0
            state_msg.pose.orientation.z = qz
            state_msg.pose.orientation.w = qw
            state_msg.reference_frame = "world"
            
            self.pub.publish(state_msg)
            self.rate.sleep()

if __name__ == "__main__":
    try:
        target = MovingTarget()
        target.run()
    except rospy.ROSInterruptException:
        pass
