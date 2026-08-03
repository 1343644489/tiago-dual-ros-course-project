#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 3: Active visual search, active head gaze, and safe dynamic follow.
This node tracks a moving ArUco marker cart using relative visual pose and laser scans.
"""

import math
import signal
import sys
import threading
import time
from collections import deque

import actionlib
import rospy
import tf2_geometry_msgs
import tf2_ros
from control_msgs.msg import PointHeadAction, PointHeadGoal
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Empty



def clamp(value, low, high):
    return max(low, min(high, value))


class ArucoFollower:
    def __init__(self):
        rospy.init_node("tiago_aruco_follower")

        # Parameters
        self.pose_topic = rospy.get_param("~pose_topic", "/aruco_single/pose")
        self.cmd_topic = rospy.get_param("~cmd_topic", "/key_vel")
        self.desired_distance = float(rospy.get_param("~desired_distance", 1.15))
        # Conservative limits keep the RGB image sharp on the 0.075m/s room
        # loop and prevent a brief pose dropout from becoming a violent sweep.
        self.max_linear = float(rospy.get_param("~max_linear_speed", 0.24))
        self.max_angular = float(rospy.get_param("~max_angular_speed", 0.65))
        self.k_linear = float(rospy.get_param("~linear_gain", 0.90))
        self.k_angular = float(rospy.get_param("~angular_gain", 2.20))
        self.search_speed = float(rospy.get_param("~search_speed", -0.14))
        self.pose_timeout = float(rospy.get_param("~pose_timeout", 0.75))
        self.reacquire_timeout = float(rospy.get_param("~reacquire_timeout", 8.0))
        self.reacquire_hold = float(rospy.get_param("~reacquire_hold", 1.25))
        self.safety_distance = float(rospy.get_param("~safety_distance", 0.48))
        self.lock_samples = int(rospy.get_param("~lock_samples", 5))
        # Recording mode is continuous by default: neither a lap-complete
        # message nor a timer stops the follower.  Positive timeout values or
        # auto_finish:=true can still be requested explicitly for benchmarks.
        self.auto_finish = bool(rospy.get_param("~auto_finish", False))
        self.follow_duration = float(rospy.get_param("~follow_duration", 0.0))
        self.mission_timeout = float(rospy.get_param("~mission_timeout", 0.0))

        # Publishers & Subscribers
        self.cmd_pub = rospy.Publisher(self.cmd_topic, Twist, queue_size=1)
        self.state_pub = rospy.Publisher("~state", String, queue_size=1, latch=True)
        self.start_pub = rospy.Publisher(
            "/task3/start_target", Empty, queue_size=1, latch=True)
        self.target_finished_sub = rospy.Subscriber(
            "/task3/target_finished", Empty,
            self.target_finished_callback, queue_size=1)
        
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        
        self.pose_sub = rospy.Subscriber(self.pose_topic, PoseStamped, self.pose_callback, queue_size=1)
        self.scan_sub = rospy.Subscriber("/scan", LaserScan, self.scan_callback, queue_size=1)
        self.scan_raw_sub = rospy.Subscriber("/scan_raw", LaserScan, self.scan_callback, queue_size=1)

        self.head_client = actionlib.SimpleActionClient("/head_controller/point_head_action", PointHeadAction)

        # State machine variables
        self.state = "STARTING"
        self.filtered_pose = None
        self.last_pose_wall = None
        self.first_lost_wall = None
        self.last_scan_wall = None
        self.front_clearance = float("inf")
        self.pose_history = deque(maxlen=max(8, self.lock_samples))
        self.last_head_command_wall = 0.0
        self.last_seen_angle = -0.54 # Default towards the target
        self.last_seen_direction = -1.0
        self.last_cmd_linear = 0.0
        self.last_cmd_angular = 0.0
        self.shutdown_requested = False
        self.reacquire_sweep_started = False
        self.target_started = False
        self.target_finished = False
        self.pre_follow_stable_cycles = 0
        self.recovery_return_state = "PRE_FOLLOW"
        self.safety_return_state = "PRE_FOLLOW"

        # Evaluation & Statistics
        self.mission_start_wall = None
        self.active_follow_time = 0.0
        self.follow_tick_wall = None
        self.distance_errors = []
        self.angle_errors = []
        self.lost_count = 0
        self.reacquire_success_count = 0
        self.safety_stop_count = 0

        rospy.on_shutdown(self.stop)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, _signum, _frame):
        self.shutdown_requested = True

    def set_state(self, state, message=None):
        if state != self.state:
            self.state = state
            self.state_pub.publish(String(data=state))
            if message:
                rospy.loginfo("[Task 3 / %s] %s", state, message)

    def target_finished_callback(self, _msg):
        self.target_finished = True

    def pose_callback(self, msg):
        try:
            if msg.header.frame_id != "base_footprint":
                transform = self.tf_buffer.lookup_transform(
                    "base_footprint", msg.header.frame_id, rospy.Time(0),
                    rospy.Duration(0.05))
                msg = tf2_geometry_msgs.do_transform_pose(msg, transform)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            rospy.logwarn_throttle(2.0, "[Task 3] TF conversion to base_footprint failed, waiting...")
            return

        p = msg.pose.position
        if not all(math.isfinite(v) for v in (p.x, p.y, p.z)):
            return
        if p.x <= 0.05 or math.hypot(p.x, p.y) > 8.0:
            return

        # Low-pass filter to smooth out pose detection jitter.  After a real
        # detection gap, reset rather than blend the new observation with a
        # stale target position from before recovery.
        callback_wall = time.monotonic()
        alpha = 0.58
        if (self.filtered_pose is None or self.last_pose_wall is None or
                callback_wall - self.last_pose_wall > self.pose_timeout):
            self.filtered_pose = [p.x, p.y, p.z]
            self.pose_history.clear()
        else:
            self.filtered_pose = [
                alpha * p.x + (1.0 - alpha) * self.filtered_pose[0],
                alpha * p.y + (1.0 - alpha) * self.filtered_pose[1],
                alpha * p.z + (1.0 - alpha) * self.filtered_pose[2],
            ]
        self.last_pose_wall = callback_wall
        self.pose_history.append((p.x, p.y, p.z, self.last_pose_wall))
        self.last_seen_angle = math.atan2(self.filtered_pose[1], self.filtered_pose[0])
        if abs(self.last_seen_angle) >= math.radians(1.0):
            self.last_seen_direction = 1.0 if self.last_seen_angle > 0.0 else -1.0

    def scan_callback(self, msg):
        if not msg.ranges or msg.angle_increment == 0.0:
            return
        half_cone = math.radians(24.0)
        valid = []
        for index, value in enumerate(msg.ranges):
            angle = msg.angle_min + index * msg.angle_increment
            if abs(angle) <= half_cone and math.isfinite(value) and value > 0.02:
                valid.append(value)
        if valid:
            self.front_clearance = min(valid)
            self.last_scan_wall = time.monotonic()

    def pose_is_fresh(self, now=None):
        if now is None:
            now = time.monotonic()
        return (self.last_pose_wall is not None and
                now - self.last_pose_wall <= self.pose_timeout)

    def marker_is_locked(self, now):
        recent = [sample for sample in self.pose_history if now - sample[3] <= 1.0]
        if len(recent) < self.lock_samples:
            return False
        xs = [sample[0] for sample in recent[-self.lock_samples:]]
        ys = [sample[1] for sample in recent[-self.lock_samples:]]
        return max(xs) - min(xs) < 0.18 and max(ys) - min(ys) < 0.18

    def send_head_target(self, x, y, z, force=False):
        now = time.monotonic()
        if not force and now - self.last_head_command_wall < 0.24:
            return
        goal = PointHeadGoal()
        goal.target.header.stamp = rospy.Time(0)
        goal.target.header.frame_id = "base_footprint"
        goal.target.point.x = max(0.35, x)
        goal.target.point.y = y
        goal.target.point.z = clamp(z, 0.75, 1.80)
        goal.pointing_frame = "xtion_rgb_optical_frame"
        goal.pointing_axis.x = 0.0
        goal.pointing_axis.y = 0.0
        goal.pointing_axis.z = 1.0
        goal.min_duration = rospy.Duration(0.18)
        goal.max_velocity = 0.55
        self.head_client.send_goal(goal)
        self.last_head_command_wall = now

    def command_velocity(self, linear, angular, immediate=False):
        linear = clamp(linear, -self.max_linear, self.max_linear)
        angular = clamp(angular, -self.max_angular, self.max_angular)
        if not immediate:
            # Acceleration limiting to avoid head/camera shaking
            linear = clamp(linear, self.last_cmd_linear - 0.015, self.last_cmd_linear + 0.015)
            angular = clamp(angular, self.last_cmd_angular - 0.045, self.last_cmd_angular + 0.045)
        msg = Twist()
        msg.linear.x = linear
        msg.angular.z = angular
        self.cmd_pub.publish(msg)
        self.last_cmd_linear = linear
        self.last_cmd_angular = angular

    def stop(self):
        if not hasattr(self, "cmd_pub"):
            return
        msg = Twist()
        for _ in range(4):
            try:
                self.cmd_pub.publish(msg)
                rospy.sleep(0.03)
            except (rospy.ROSException, rospy.ROSInterruptException):
                break
        self.last_cmd_linear = 0.0
        self.last_cmd_angular = 0.0

    def follow_control(self, distance, angle):
        """Return a smooth forward/turn command for static or moving target."""
        distance_error = distance - self.desired_distance
        linear_scale = clamp(1.0 - abs(angle) / 0.45, 0.20, 1.0)
        # Reverse gently as well as advance.  On a compact indoor loop the
        # leader can temporarily curve back towards the follower; forward-only
        # control would let the separation collapse until the laser stop.
        linear = self.k_linear * distance_error * linear_scale
        angular = self.k_angular * angle
        if linear > 0.0 and abs(angle) > math.radians(15.0):
            linear = 0.0
        return linear, angular, distance_error

    def begin_recovery(self, now, return_state):
        """Stop immediately and initialize two-stage visual recovery."""
        self.stop()
        self.lost_count += 1
        self.first_lost_wall = now
        self.follow_tick_wall = None
        self.reacquire_sweep_started = False
        self.recovery_return_state = return_state
        age = now - self.last_pose_wall if self.last_pose_wall else float("inf")
        rospy.logwarn(
            "[Task 3 / LOST] pose age=%.2fs, last angle=%+.1fdeg; "
            "holding still before any base sweep.",
            age, math.degrees(self.last_seen_angle))
        self.set_state(
            "REACQUIRING",
            "Visual target lost. Holding gaze before local recovery.")

    def run(self):
        rospy.loginfo("[Task 3] Waiting for PointHead action server...")
        head_ready = threading.Event()

        def wait_for_head_server():
            self.head_client.wait_for_server()
            head_ready.set()

        waiter = threading.Thread(target=wait_for_head_server, name="wait_for_point_head_server")
        waiter.daemon = True
        waiter.start()
        
        head_deadline = time.monotonic() + 35.0
        last_wait_log = 0.0
        while not head_ready.wait(0.10) and not rospy.is_shutdown() and not self.shutdown_requested:
            now_wall = time.monotonic()
            if now_wall - last_wait_log >= 5.0:
                remaining = max(0.0, head_deadline - now_wall)
                rospy.loginfo("[Task 3] Head controller not ready, waiting (%.0fs remaining)...", remaining)
                last_wait_log = now_wall
            if now_wall >= head_deadline:
                break

        if not head_ready.is_set():
            rospy.logerr("[Task 3] Timeout waiting for PointHead action server.")
            return False

        rospy.loginfo("[Task 3] PointHead action server connected successfully.")

        # 🌟【急停保护】确保在搜索前，底盘不保留任何残留速度
        self.stop()

        # Look straight ahead at marker height
        self.send_head_target(2.0, 0.0, 1.25, force=True)
        rospy.sleep(1.0)
        
        self.set_state("SEARCHING", "Starting slow rotation to search for ArUco 150 marker.")
        self.mission_start_wall = time.monotonic()
        rate = rospy.Rate(15)

        while not rospy.is_shutdown() and not self.shutdown_requested:
            now = time.monotonic()
            if (self.mission_timeout > 0.0 and
                    now - self.mission_start_wall >= self.mission_timeout):
                self.stop()
                self.set_state("FAILED", "Mission wall-clock timeout reached.")
                return False
            fresh = self.pose_is_fresh(now)

            if self.state == "SEARCHING":
                if fresh and self.marker_is_locked(now):
                    self.stop()
                    self.set_state("LOCKING", "Target detected! Locking target position...")
                    continue
                self.command_velocity(0.0, self.search_speed)
                rospy.loginfo_throttle(2.0, "[Task 3 / SEARCHING] Searching... waiting for stable visual lock.")

            elif self.state == "LOCKING":
                self.stop()
                # Verify stability for 10 cycles (approx 0.6 seconds)
                if fresh and self.marker_is_locked(now):
                    x, y, z = self.filtered_pose
                    self.send_head_target(x, y, z, force=True)
                    if self.target_started:
                        self.follow_tick_wall = time.monotonic()
                        self.set_state(
                            "FOLLOWING",
                            "Target locked again. Resuming dynamic follow...")
                    else:
                        self.pre_follow_stable_cycles = 0
                        self.set_state(
                            "PRE_FOLLOW",
                            "Target locked. Approaching the stationary cart before motion trigger...")
                else:
                    self.set_state("SEARCHING", "Lock failed, resuming search...")

            elif self.state == "PRE_FOLLOW":
                # First reach a controlled standoff while the cart is still.
                # Starting dynamic evaluation from a 2.3m catch-up transient
                # needlessly increases blur and makes the statistics misleading.
                if not fresh:
                    self.pre_follow_stable_cycles = 0
                    self.begin_recovery(now, "PRE_FOLLOW")
                    continue

                x, y, z = self.filtered_pose
                distance = math.hypot(x, y)
                angle = math.atan2(y, x)
                self.send_head_target(x, y, z)

                scan_fresh = (self.last_scan_wall is not None and
                              now - self.last_scan_wall < 1.0)
                if scan_fresh and self.front_clearance < self.safety_distance:
                    self.stop()
                    self.safety_stop_count += 1
                    self.safety_return_state = "PRE_FOLLOW"
                    self.set_state(
                        "SAFETY_STOP",
                        f"Front obstacle detected at {self.front_clearance:.2f}m during pre-follow.")
                    continue

                linear, angular, distance_error = self.follow_control(
                    distance, angle)
                if (abs(distance_error) <= 0.09 and
                        abs(angle) <= math.radians(3.0)):
                    self.command_velocity(0.0, 0.0)
                    self.pre_follow_stable_cycles += 1
                else:
                    self.pre_follow_stable_cycles = 0
                    self.command_velocity(linear, angular)

                rospy.loginfo_throttle(
                    1.0,
                    "[Task 3 / PRE_FOLLOW] Distance=%.3fm, angle=%+.1fdeg, "
                    "stable=%d/8; cart remains stationary.",
                    distance, math.degrees(angle), self.pre_follow_stable_cycles)

                if self.pre_follow_stable_cycles >= 8:
                    self.stop()
                    rospy.logwarn(
                        "[Task 3 / PRE_FOLLOW] Standoff verified at %.3fm. "
                        "Starting the living-room lap now.", distance)
                    self.start_pub.publish(Empty())
                    self.target_started = True
                    self.active_follow_time = 0.0
                    self.distance_errors.clear()
                    self.angle_errors.clear()
                    self.follow_tick_wall = time.monotonic()
                    self.set_state(
                        "FOLLOWING",
                        "Cart motion triggered. Continuous visual following is active; press Ctrl-C to stop.")

            elif self.state == "FOLLOWING":
                # Count only time with a fresh visual lock.  Recovery and
                # safety-stop time cannot be counted as successful following.
                if self.follow_tick_wall is None:
                    self.follow_tick_wall = now
                tick = clamp(now - self.follow_tick_wall, 0.0, 0.20)
                self.follow_tick_wall = now

                if fresh:
                    self.active_follow_time += tick
                if self.auto_finish and self.target_finished:
                    self.stop()
                    self.set_state(
                        "FINISHED",
                        "Cart completed its living-room entry and one full lap.")
                    continue
                if (self.follow_duration > 0.0 and
                        self.active_follow_time >= self.follow_duration):
                    self.stop()
                    self.set_state(
                        "FINISHED",
                        "Configured follow-time ceiling reached.")
                    continue

                if not fresh:
                    self.begin_recovery(now, "FOLLOWING")
                    continue

                x, y, z = self.filtered_pose
                distance = math.hypot(x, y)
                angle = math.atan2(y, x)
                self.send_head_target(x, y, z)

                # Laser safety check
                scan_fresh = (self.last_scan_wall is not None and now - self.last_scan_wall < 1.0)
                if scan_fresh and self.front_clearance < self.safety_distance:
                    self.stop()
                    self.safety_stop_count += 1
                    self.follow_tick_wall = None
                    self.safety_return_state = "FOLLOWING"
                    self.set_state("SAFETY_STOP", f"Front obstacle detected at {self.front_clearance:.2f}m. Emergency stop!")
                    continue

                linear, angular, distance_error = self.follow_control(
                    distance, angle)

                self.command_velocity(linear, angular)

                # Record stats
                self.distance_errors.append(abs(distance_error))
                self.angle_errors.append(abs(angle))

                rospy.loginfo_throttle(
                    1.0,
                    f"[Task 3 / FOLLOWING] Distance: {distance:.3f}m (Error: {distance_error:+.3f}m), "
                    f"Angle: {math.degrees(angle):+.1f}deg, Laser: {self.front_clearance:.2f}m, "
                    f"Valid follow: {self.active_follow_time:.1f}s; continuous follow active"
                )

            elif self.state == "REACQUIRING":
                if fresh and self.marker_is_locked(now):
                    self.stop()
                    self.reacquire_success_count += 1
                    self.first_lost_wall = None
                    self.reacquire_sweep_started = False
                    if self.recovery_return_state == "FOLLOWING":
                        self.follow_tick_wall = now
                    self.set_state(
                        self.recovery_return_state,
                        "Reacquired target. Resuming the interrupted phase.")
                    continue

                if self.first_lost_wall is None:
                    self.first_lost_wall = now

                if now - self.first_lost_wall > self.reacquire_timeout:
                    self.pose_history.clear()
                    self.filtered_pose = None
                    self.last_pose_wall = None
                    self.send_head_target(2.0, 0.0, 1.25, force=True)
                    self.set_state("SEARCHING", "Reacquire timeout. Reverting to full search pattern.")
                    continue

                lost_elapsed = now - self.first_lost_wall
                if lost_elapsed <= self.reacquire_hold:
                    # Most ArUco losses are short image-processing gaps.  Do
                    # not rotate the base away from a marker that is still in
                    # front of the camera; keep the last gaze and wait first.
                    self.command_velocity(0.0, 0.0, immediate=True)
                    if self.filtered_pose is not None:
                        self.send_head_target(*self.filtered_pose)
                    rospy.loginfo_throttle(
                        0.8,
                        "[Task 3 / REACQUIRING] Holding gaze for transient dropout (%.1f/%.1fs)...",
                        lost_elapsed, self.reacquire_hold)
                    rate.sleep()
                    continue

                # Only after the hold phase, center the head and rotate slowly
                # towards the last meaningful side on which the target appeared.
                if not self.reacquire_sweep_started:
                    self.send_head_target(2.0, 0.0, 1.25, force=True)
                    self.reacquire_sweep_started = True
                self.command_velocity(0.0, self.last_seen_direction * 0.07)
                rospy.loginfo_throttle(
                    1.5,
                    "[Task 3 / REACQUIRING] Dropout persisted; sweeping base in last-seen direction...")

            elif self.state == "SAFETY_STOP":
                self.stop()
                rospy.logwarn_throttle(2.0, f"[Task 3 / SAFETY_STOP] Front clearance ({self.front_clearance:.2f}m) unsafe. Waiting...")
                if self.front_clearance > self.safety_distance + 0.12:
                    rospy.loginfo("[Task 3 / SAFETY_STOP] Front clearance restored. Resuming task...")
                    if self.safety_return_state == "FOLLOWING":
                        self.follow_tick_wall = now
                    self.set_state(
                        self.safety_return_state,
                        "Resuming the interrupted phase after safety stop.")

            elif self.state == "FINISHED":
                self.stop()
                return True

            elif self.state == "FAILED":
                self.stop()
                return False

            rate.sleep()

        self.stop()
        return False

    def print_summary(self):
        self.stop()
        if not self.distance_errors:
            rospy.logwarn("[Task 3] No follow statistics recorded.")
            return

        mean_dist_err = sum(self.distance_errors) / len(self.distance_errors)
        max_dist_err = max(self.distance_errors)
        mean_angle_err = math.degrees(sum(self.angle_errors) / len(self.angle_errors))

        rospy.logwarn("==================================================")
        rospy.logwarn("         [FOLLOW SUCCESS] Task 3 Summary")
        rospy.logwarn("==================================================")
        rospy.logwarn(f"Valid Visual Follow Time  : {self.active_follow_time:.1f} s")
        rospy.logwarn(f"Mean Distance Error       : {mean_dist_err:.3f} m")
        rospy.logwarn(f"Max Distance Error        : {max_dist_err:.3f} m")
        rospy.logwarn(f"Mean Angular Error        : {mean_angle_err:.2f} deg")
        rospy.logwarn(f"Target Lost Events        : {self.lost_count}")
        rospy.logwarn(f"Successful Reacquisitions : {self.reacquire_success_count}")
        rospy.logwarn(f"Safety Stop Triggers      : {self.safety_stop_count}")
        rospy.logwarn("==================================================")


def main():
    follower = ArucoFollower()
    try:
        success = follower.run()
        if success and follower.state == "FINISHED":
            follower.print_summary()
            rospy.sleep(2.0)
            sys.exit(0)
        elif follower.shutdown_requested:
            # In continuous recording mode Ctrl-C is the normal completion
            # mechanism.  The base has already received a zero command.
            follower.print_summary()
            sys.exit(0)
        else:
            sys.exit(1)
    except rospy.ROSInterruptException:
        sys.exit(1)


if __name__ == "__main__":
    main()
