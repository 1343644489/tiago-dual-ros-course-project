#!/usr/bin/env python3
import sys
import select
import termios
import tty
import rospy
from gazebo_msgs.msg import ModelState, ModelStates
from std_msgs.msg import Empty
import math
import time

msg = """
========================================
       TIAGo Cart Teleop Keyboard
========================================
Drive the target cart with WASD keys:
              w (Forward)
   a (Move Left)    d (Move Right)
              s (Backward)

The cart's marker will automatically orient
to face the robot to ensure continuous visual tracking!

Press Spacebar to trigger follow start.
Press Ctrl-C to quit.
========================================
"""

moveBindings = {
    # Match the operator's Gazebo recording view:
    # W/S = forward/backward, A/D = left/right.
    'w': (-0.4, 0.0),  # forward  (-X)
    's': (0.4, 0.0),   # backward (+X)
    'a': (0.0, -0.4),  # left     (-Y)
    'd': (0.0, 0.4),   # right    (+Y)
}

class TeleopCart:
    def __init__(self):
        self.pub = rospy.Publisher('/gazebo/set_model_state', ModelState, queue_size=1)
        self.start_pub = rospy.Publisher('/task3/start_target', Empty, queue_size=1, latch=True)
        self.sub = rospy.Subscriber('/gazebo/model_states', ModelStates, self.model_states_callback)
        
        self.x = 1.5
        self.y = 0.0
        self.robot_xy = None
        self.started = False
        
    def model_states_callback(self, msg):
        try:
            index = msg.name.index('tiago_dual')
            pose = msg.pose[index]
            self.robot_xy = (pose.position.x, pose.position.y)
        except ValueError:
            pass

    def run(self):
        settings = termios.tcgetattr(sys.stdin)
        
        # Publish start message to let robot node know it can start
        self.start_pub.publish(Empty())
        
        print(msg)
        rate = rospy.Rate(30)
        last_time = rospy.get_time()
        
        try:
            while not rospy.is_shutdown():
                # Read keyboard non-blocking
                tty.setraw(sys.stdin.fileno())
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                key = sys.stdin.read(1) if rlist else ''
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
                
                dt = rospy.get_time() - last_time
                last_time = rospy.get_time()
                if dt <= 0:
                    dt = 0.033
                
                dx = 0
                dy = 0
                
                if key in moveBindings:
                    dx = moveBindings[key][0] * dt
                    dy = moveBindings[key][1] * dt
                elif key == ' ':
                    self.start_pub.publish(Empty())
                    print("\n[Teleop] Follow start signal triggered!")
                elif key == '\x03':  # Ctrl-C
                    break
                
                self.x += dx
                self.y += dy
                
                # Dynamic yaw towards robot
                if self.robot_xy is not None:
                    yaw = math.atan2(self.robot_xy[1] - self.y, self.robot_xy[0] - self.x)
                else:
                    yaw = math.pi
                
                # Publish state
                state = ModelState()
                state.model_name = 'task3_follow_cart'
                state.pose.position.x = self.x
                state.pose.position.y = self.y
                state.pose.position.z = 0.0
                state.pose.orientation.x = 0.0
                state.pose.orientation.y = 0.0
                state.pose.orientation.z = math.sin(yaw / 2.0)
                state.pose.orientation.w = math.cos(yaw / 2.0)
                
                self.pub.publish(state)
                rate.sleep()
                
        except Exception as e:
            print(e)
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)

if __name__ == '__main__':
    rospy.init_node('teleop_cart')
    teleop = TeleopCart()
    teleop.run()
