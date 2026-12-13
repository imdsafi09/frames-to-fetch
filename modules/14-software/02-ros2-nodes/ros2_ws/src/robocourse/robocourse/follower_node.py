"""follower_node: pure pursuit (Lesson 8.4) along the latest plan.

  subscribes  /plan      nav_msgs/Path
  uses TF     map -> base_link
  publishes   /cmd_vel   geometry_msgs/Twist   (20 Hz while following)
"""

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from tf2_ros import Buffer, TransformListener, TransformException

from robocourse import core


class FollowerNode(Node):
    def __init__(self):
        super().__init__("follower")
        self.declare_parameter("lookahead", 0.4)
        self.declare_parameter("speed", 0.4)
        self.declare_parameter("rate", 20.0)
        self.path = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(Path, "plan", self.on_plan, 10)
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_timer(1.0 / self.get_parameter("rate").value, self.tick)

    def on_plan(self, msg):
        self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.get_logger().info(f"following a path of {len(self.path)} points")

    def tick(self):
        if not self.path:
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
        except TransformException as e:
            self.get_logger().warning(f"no pose: {e}", throttle_duration_sec=1.0)
            return
        q = tf.transform.rotation
        pose = (tf.transform.translation.x, tf.transform.translation.y, core.quaternion_to_yaw(q.x, q.y, q.z, q.w))
        v, om, done = core.pure_pursuit_cmd(pose, self.path, self.get_parameter("lookahead").value,
                                            self.get_parameter("speed").value)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, om
        self.pub.publish(cmd)
        if done:
            self.get_logger().info("goal reached")
            self.path = None


def main(args=None):
    rclpy.init(args=args)
    node = FollowerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
