#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Validate the SLAM inputs and perform one controlled 360-degree scan."""

import math
import sys
import time

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from tf.transformations import euler_from_quaternion


class MappingWarmup:
    def __init__(self):
        rospy.init_node('tiago_mapping_warmup')
        self.angular_speed = abs(rospy.get_param('~angular_speed', 0.32))
        self.target_rotation = 2.0 * math.pi
        self.timeout = rospy.get_param('~timeout', 32.0)
        self.publisher = rospy.Publisher('/key_vel', Twist, queue_size=1)
        self.last_yaw = None
        self.accumulated_rotation = 0.0
        self.map_msg = None
        self.scan_ok = False
        rospy.on_shutdown(self.stop)

    @staticmethod
    def normalize_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        if self.last_yaw is not None:
            delta = self.normalize_angle(yaw - self.last_yaw)
            # Ignore a corrupt odometry discontinuity instead of prematurely
            # declaring the scan complete.
            if abs(delta) < 0.35:
                self.accumulated_rotation += abs(delta)
        self.last_yaw = yaw

    def map_callback(self, msg):
        self.map_msg = msg

    def scan_callback(self, msg):
        finite = [r for r in msg.ranges
                  if math.isfinite(r) and msg.range_min < r < msg.range_max]
        self.scan_ok = len(finite) >= 20

    def stop(self):
        if hasattr(self, 'publisher'):
            self.publisher.publish(Twist())

    def wait_for_stack(self):
        rospy.loginfo('[Mapping Warmup] 等待激光、里程计和实时地图...')
        rospy.Subscriber('/mobile_base_controller/odom', Odometry,
                         self.odom_callback, queue_size=5)
        rospy.Subscriber('/map', OccupancyGrid,
                         self.map_callback, queue_size=1)
        rospy.Subscriber('/scan', LaserScan,
                         self.scan_callback, queue_size=1)
        # Gazebo /clock can jump from zero to the current simulation timestamp
        # just after a node starts.  A monotonic wall clock avoids a false
        # startup timeout during that transition.
        deadline = time.monotonic() + 15.0
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            if self.last_yaw is not None and self.map_msg is not None and self.scan_ok:
                rospy.loginfo('[Mapping Warmup] SLAM 输入链路健康。')
                return True
            rate.sleep()
        rospy.logerr(
            '[Mapping Warmup] SLAM 输入不完整: odom=%s, map=%s, scan=%s',
            self.last_yaw is not None, self.map_msg is not None, self.scan_ok)
        return False

    def map_statistics(self):
        if self.map_msg is None:
            return None
        data = self.map_msg.data
        known = sum(value >= 0 for value in data)
        occupied = sum(value >= 65 for value in data)
        free = sum(0 <= value <= 19 for value in data)
        return known, free, occupied

    def run(self):
        if not self.wait_for_stack():
            return False
        rospy.logwarn(
            '[Mapping Warmup] 开始低速原地旋转一周；请勿同时运行键盘遥控。')
        twist = Twist()
        twist.angular.z = self.angular_speed
        start = time.monotonic()
        next_report = math.pi / 4.0
        rate = rospy.Rate(15)
        while not rospy.is_shutdown():
            if self.accumulated_rotation >= self.target_rotation:
                break
            if time.monotonic() - start > self.timeout:
                self.stop()
                rospy.logerr(
                    '[Mapping Warmup] 旋转超时，仅完成 %.1f°。',
                    math.degrees(self.accumulated_rotation))
                return False
            self.publisher.publish(twist)
            if self.accumulated_rotation >= next_report:
                rospy.loginfo(
                    '[Mapping Warmup] 已扫描 %.0f° / 360°',
                    math.degrees(self.accumulated_rotation))
                next_report += math.pi / 4.0
            rate.sleep()

        self.stop()
        rospy.sleep(2.0)
        stats = self.map_statistics()
        if stats is None:
            return False
        known, free, occupied = stats
        rospy.logwarn(
            '[Mapping Warmup] 360° 初始扫描完成：已知栅格=%d, '
            '空闲=%d, 障碍=%d。现在可以开始低速探索。',
            known, free, occupied)
        return known >= 500 and free >= 200 and occupied >= 20


if __name__ == '__main__':
    try:
        ok = MappingWarmup().run()
        sys.exit(0 if ok else 1)
    except rospy.ROSInterruptException:
        sys.exit(1)
