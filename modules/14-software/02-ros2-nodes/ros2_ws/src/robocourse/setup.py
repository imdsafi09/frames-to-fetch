import os
from glob import glob

from setuptools import setup

package_name = "robocourse"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "maps"), glob("maps/*.txt")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="The robotics course's algorithms as ROS 2 nodes",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "sim_node = robocourse.sim_node:main",
            "map_node = robocourse.map_node:main",
            "odometry_node = robocourse.odometry_node:main",
            "planner_node = robocourse.planner_node:main",
            "follower_node = robocourse.follower_node:main",
        ],
    },
)