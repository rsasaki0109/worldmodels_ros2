"""A 3D LiDAR to predicted occupancy, in RViz: nothing to train or download, no GPU.

    ros2 launch world_model_viz lidar_forecast_demo.launch.py

Loops a 24 s Gazebo recording (demo/gz_walkers) through lidar_forecast_node. Four
pedestrians stop, turn and change speed at random. In RViz: the LiDAR points (white)
and the predicted cells (green = 0.5 s ahead, red = 2 s and higher up; the fainter,
the less likely). Set rviz:=false on headless machines, and change_rate:=0.0 for one
certain future per pedestrian.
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
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("world_model_viz")
    # the bag's clock: when the bag starts over, TF and RViz must forget the last round
    sim = {"use_sim_time": True}
    # run ros2 with the interpreter of this launch, whatever python3 is in PATH
    ros2 = [sys.executable, shutil.which("ros2") or "ros2"]

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("rate", default_value="1.0", description="playback speed"),
        DeclareLaunchArgument("change_rate", default_value="0.3",
                              description="how often people stop, turn or set off (1/s); 0.0: never"),
        Node(package="world_model_runtime", executable="lidar_forecast_node", output="screen",
             remappings=[("points", "/lidar/points")],
             parameters=[sim, {"change_rate": ParameterValue(LaunchConfiguration("change_rate"),
                                                             value_type=float)}]),
        Node(package="world_model_viz", executable="occupancy_marker_node", name="world_model_viz",
             output="screen", parameters=[
                 sim, {"frame_id": "base_link", "threshold": 3, "min_alpha": 0.0}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="screen", parameters=[sim],
             arguments=["-d", os.path.join(share, "rviz", "lidar_forecast.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
        TimerAction(period=3.0, actions=[ExecuteProcess(
            cmd=ros2 + ["bag", "play", os.path.join(share, "demo", "gz_walkers"), "--loop", "--clock", "100",
                        "--rate", LaunchConfiguration("rate"), "--disable-keyboard-controls"],
            output="screen")]),
    ])
