"""odometry_node: wheel odometry (Lesson 8.3) from the wheels' joint states.

  subscribes  /joint_states   sensor_msgs/JointState
  publishes   /odom           nav_msgs/Odometry
              TF              odom -> base_link
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from robocourse import core


class OdometryNode(Node):
    def __init__(self):
        super().__init__("odometry")
        self.declare_parameter("wheel_base", 0.30)
        self.declare_parameter("wheel_radius", 0.05)
        self.declare_parameter("start", [1.0, 1.0, 0.0])
        self.wb = self.get_parameter("wheel_base").value
        self.wr = self.get_parameter("wheel_radius").value
        self.pose = tuple(self.get_parameter("start").value)
        self.last = None
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.pub = self.create_publisher(Odometry, "odom", 10)
        self.tf = TransformBroadcaster(self)

    def on_joints(self, msg):
        t = core.stamp_to_sec(msg.header.stamp.sec, msg.header.stamp.nanosec)
        il, ir = msg.name.index("left_wheel_joint"), msg.name.index("right_wheel_joint")
        vl, vr = msg.velocity[il] * self.wr, msg.velocity[ir] * self.wr
        if self.last is not None and t > self.last:
            self.pose = core.diff_drive_odometry(self.pose, vl, vr, self.wb, t - self.last)
        self.last = t
        x, y, th = self.pose
        qx, qy, qz, qw = core.yaw_to_quaternion(th)

        odom = Odometry()
        odom.header.stamp = msg.header.stamp                 # the time the wheels were measured, not "now"
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.x, odom.pose.pose.orientation.y = qx, qy
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qz, qw
        odom.twist.twist.linear.x = 0.5 * (vl + vr)
        odom.twist.twist.angular.z = (vr - vl) / self.wb
        self.pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp = msg.header.stamp
        tf.header.frame_id, tf.child_frame_id = "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.x, tf.transform.rotation.y = qx, qy
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        self.tf.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = OdometryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
