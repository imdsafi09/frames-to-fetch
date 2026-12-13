"""Start the whole robot: ros2 launch robocourse robot.launch.py [lookahead:=0.6] [speed:=0.5]"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    lookahead = LaunchConfiguration("lookahead")
    speed = LaunchConfiguration("speed")
    return LaunchDescription([
        DeclareLaunchArgument("lookahead", default_value="0.4", description="pure pursuit lookahead (m)"),
        DeclareLaunchArgument("speed", default_value="0.4", description="cruising speed (m/s)"),
        Node(package="robocourse", executable="sim_node", name="sim"),
        Node(package="robocourse", executable="map_node", name="map_server"),
        Node(package="robocourse", executable="odometry_node", name="odometry"),
        Node(package="robocourse", executable="planner_node", name="planner"),
        Node(package="robocourse", executable="follower_node", name="follower",
             parameters=[{"lookahead": lookahead, "speed": speed}]),
        # no localization yet: the map and odom frames coincide
        Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom",
             arguments=["--frame-id", "map", "--child-frame-id", "odom"]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="base_to_laser",
             arguments=["--x", "0.1", "--frame-id", "base_link", "--child-frame-id", "laser"]),
    ])