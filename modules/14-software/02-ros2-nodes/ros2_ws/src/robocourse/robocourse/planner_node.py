"""planner_node: A* (Lesson 11.2) on the map, from wherever the robot is to a goal.

  subscribes  /map         nav_msgs/OccupancyGrid       (transient local: it gets the map even if it starts late)
              /goal_pose   geometry_msgs/PoseStamped    (what RViz's "2D Goal Pose" tool publishes)
  uses TF     map -> base_link
  publishes   /plan        nav_msgs/Path
"""

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from tf2_ros import Buffer, TransformListener, TransformException

from robocourse import core
from robocourse.map_node import MAP_QOS


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner")
        self.declare_parameter("robot_radius", 0.25)
        self.grid = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, "map", self.on_map, MAP_QOS)
        self.create_subscription(PoseStamped, "goal_pose", self.on_goal, 10)
        self.pub = self.create_publisher(Path, "plan", 10)

    def on_map(self, msg):
        self.grid = core.grid_from_msg(msg.info.width, msg.info.height, msg.data)
        self.res = msg.info.resolution
        self.ox, self.oy = msg.info.origin.position.x, msg.info.origin.position.y
        r = self.get_parameter("robot_radius").value / self.res
        self.blocked = core.inflate(self.grid, r)
        self.get_logger().info(f"got the map: {msg.info.width} x {msg.info.height}, inflated by {r:.1f} cells")

    def on_goal(self, msg):
        if self.grid is None:
            self.get_logger().warning("no map yet")
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time())        # the latest available
        except TransformException as e:
            self.get_logger().warning(f"where am I? {e}")
            return
        sx, sy = tf.transform.translation.x, tf.transform.translation.y
        gx, gy = msg.pose.position.x, msg.pose.position.y
        start = core.world_to_grid(sx, sy, self.ox, self.oy, self.res)
        goal = core.world_to_grid(gx, gy, self.ox, self.oy, self.res)
        cells = core.astar(self.blocked, start, goal)
        if not cells:
            self.get_logger().warning(f"no path from ({sx:.2f}, {sy:.2f}) to ({gx:.2f}, {gy:.2f})")
            return
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = "map"
        for i, j in cells:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = core.grid_to_world(i, j, self.ox, self.oy, self.res)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        path.poses[-1].pose.position.x, path.poses[-1].pose.position.y = gx, gy
        self.pub.publish(path)
        self.get_logger().info(f"planned {len(cells)} cells to ({gx:.2f}, {gy:.2f})")


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
