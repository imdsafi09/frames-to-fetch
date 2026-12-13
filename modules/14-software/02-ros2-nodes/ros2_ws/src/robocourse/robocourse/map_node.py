"""map_node: publishes the map once, for every node that starts now or later.

  publishes   /map   nav_msgs/OccupancyGrid   (once; reliable, transient local)
"""

import os

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid

from robocourse import core


def default_map_file():
    """maps/room.txt from the installed package (or from the source tree when run from there)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("robocourse"), "maps", "room.txt")
    except Exception:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps", "room.txt")


MAP_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class MapNode(Node):
    def __init__(self):
        super().__init__("map_server")
        self.declare_parameter("map_file", "")
        self.declare_parameter("resolution", 0.1)
        path = self.get_parameter("map_file").value or default_map_file()
        with open(path) as f:
            grid = core.load_ascii_map(f.read())
        res = self.get_parameter("resolution").value

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.info.resolution = float(res)
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = [int(v) for v in grid.ravel()]              # row-major from the origin, as the message wants
        self.pub = self.create_publisher(OccupancyGrid, "map", MAP_QOS)
        self.pub.publish(msg)
        self.get_logger().info(f"map {grid.shape[1]} x {grid.shape[0]} cells at {res} m from {path}")


def main(args=None):
    rclpy.init(args=args)
    node = MapNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
