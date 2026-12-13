"""sim_node: a tiny 2D simulator standing in for Gazebo.

A differential-drive robot in the room of maps/room.txt. It takes velocity commands and publishes what the real
robot's drivers would: wheel joint states and lidar scans, both stamped. It also publishes the true pose, for
checking the rest of the system (a real robot has no such topic).

  subscribes  /cmd_vel        geometry_msgs/Twist
  publishes   /joint_states   sensor_msgs/JointState     (50 Hz)
              /scan           sensor_msgs/LaserScan      (10 Hz, frame "laser")
              /ground_truth   nav_msgs/Odometry          (50 Hz, frame "map")
"""

import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, LaserScan

from robocourse import core
from robocourse.map_node import default_map_file


class SimNode(Node):
    def __init__(self):
        super().__init__("sim")
        self.declare_parameter("map_file", "")
        self.declare_parameter("resolution", 0.1)
        self.declare_parameter("wheel_base", 0.30)
        self.declare_parameter("wheel_radius", 0.05)
        self.declare_parameter("wheel_noise", 0.02)          # m/s of random error on each wheel
        # the real robot is never quite what the software assumes: its true wheel radii and track width
        self.declare_parameter("true_wheel_radius", [0.0505, 0.0505])
        self.declare_parameter("true_wheel_base", 0.305)
        self.declare_parameter("start", [1.0, 1.0, 0.0])
        self.declare_parameter("cmd_timeout", 0.5)
        p = lambda n: self.get_parameter(n).value
        path = p("map_file") or default_map_file()
        with open(path) as f:
            self.grid = core.load_ascii_map(f.read())
        self.res, self.wb, self.wr = p("resolution"), p("wheel_base"), p("wheel_radius")
        self.true_r, self.true_wb = list(p("true_wheel_radius")), p("true_wheel_base")
        self.noise, self.timeout = p("wheel_noise"), p("cmd_timeout")
        self.pose = list(p("start"))
        self.wheel_pos = [0.0, 0.0]
        self.cmd = (0.0, 0.0)
        self.last_cmd = self.get_clock().now()
        self.rng = np.random.default_rng(int(os.environ.get("ROBOCOURSE_SEED", "0")))
        self.ticks = 0

        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.scan_pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.truth_pub = self.create_publisher(Odometry, "ground_truth", 10)
        self.dt = 0.02
        self.create_timer(self.dt, self.step)

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.last_cmd = self.get_clock().now()

    def step(self):
        now = self.get_clock().now()
        v, om = self.cmd
        if (now.nanoseconds - self.last_cmd.nanoseconds) * 1e-9 > self.timeout:     # watchdog
            v, om = 0.0, 0.0
        # the motor controller turns the wheels at the speeds the command asks for, by the nominal geometry ...
        wl = (v - om * self.wb / 2) / self.wr + self.noise / self.wr * self.rng.normal()
        wr = (v + om * self.wb / 2) / self.wr + self.noise / self.wr * self.rng.normal()
        # ... and the robot moves by its true geometry
        vl, vr = wl * self.true_r[0], wr * self.true_r[1]
        x, y, th = core.diff_drive_odometry(self.pose, vl, vr, self.true_wb, self.dt)
        i, j = core.world_to_grid(x, y, 0.0, 0.0, self.res)
        if 0 <= j < self.grid.shape[0] and 0 <= i < self.grid.shape[1] and self.grid[j, i] < 50:
            self.pose = [x, y, th]                       # (a wall stops it dead)
        self.wheel_pos[0] += wl * self.dt
        self.wheel_pos[1] += wr * self.dt

        js = JointState()
        js.header.stamp = now.to_msg()
        js.name = ["left_wheel_joint", "right_wheel_joint"]
        js.position = list(self.wheel_pos)
        js.velocity = [wl, wr]                                 # what the encoders measure: wheel rates, rad/s
        self.joint_pub.publish(js)

        gt = Odometry()
        gt.header.stamp = now.to_msg()
        gt.header.frame_id, gt.child_frame_id = "map", "base_link"
        gt.pose.pose.position.x, gt.pose.pose.position.y = self.pose[0], self.pose[1]
        qx, qy, qz, qw = core.yaw_to_quaternion(self.pose[2])
        gt.pose.pose.orientation.x, gt.pose.pose.orientation.y = qx, qy
        gt.pose.pose.orientation.z, gt.pose.pose.orientation.w = qz, qw
        self.truth_pub.publish(gt)

        self.ticks += 1
        if self.ticks % 5 == 0:
            self.publish_scan(now)

    def publish_scan(self, now):
        scan = LaserScan()
        scan.header.stamp = now.to_msg()
        scan.header.frame_id = "laser"
        n = 180
        scan.angle_min, scan.angle_max = -math.pi, math.pi - 2 * math.pi / n
        scan.angle_increment = 2 * math.pi / n
        scan.range_min, scan.range_max = 0.05, 8.0
        x, y, th = self.pose
        lx, ly = x + 0.1 * math.cos(th), y + 0.1 * math.sin(th)              # the laser sits 10 cm ahead
        angles = th + scan.angle_min + scan.angle_increment * np.arange(n)
        scan.ranges = [float(r) for r in core.raycast_grid(self.grid, 0.0, 0.0, self.res, lx, ly, angles, 8.0)]
        self.scan_pub.publish(scan)


def main(args=None):
    rclpy.init(args=args)
    node = SimNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
