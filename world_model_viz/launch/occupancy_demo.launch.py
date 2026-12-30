"""Camera to predicted occupancy with a trained head, in RViz: no download,
no account, no GPU.

    ros2 launch world_model_viz occupancy_demo.launch.py

Loops a 20 s Gazebo recording (demo/gz_crossing) through the C++ occupancy_node
with the bundled head. In RViz: the camera image, the predicted cells (green =
0.5 s ahead, red = 2 s) and, in white, the LiDAR points of the same moment, which
the model does not see. Set rviz:=false on headless machines.
"""
import os
import shutil
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("world_model_viz")
    demo = os.path.join(share, "demo")
    # every image arrives, also right after the bag starts
    reliable = {"qos_overrides./camera/image_raw.subscription.reliability": "reliable"}

    # run ros2 with the interpreter of this launch, whatever python3 is in PATH
    ros2 = [sys.executable, shutil.which("ros2") or "ros2"]

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("rate", default_value="1.0", description="playback speed"),
        Node(package="world_model_runtime", executable="occupancy_node", output="screen",
             remappings=[("image", "/camera/image_raw"), ("cmd_vel", "/cmd_vel")],
             parameters=[{"occupancy_head": os.path.join(demo, "occupancy_head_gz.npz")}, reliable]),
        Node(package="world_model_viz", executable="occupancy_marker_node", name="world_model_viz",
             output="screen", parameters=[{"frame_id": "base_link", "threshold": 50}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="screen",
             arguments=["-d", os.path.join(share, "rviz", "occupancy.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
        TimerAction(period=3.0, actions=[ExecuteProcess(
            cmd=ros2 + ["bag", "play", os.path.join(demo, "gz_crossing"), "--loop", "--rate",
                        LaunchConfiguration("rate"), "--disable-keyboard-controls"],
            output="screen")]),
    ])
