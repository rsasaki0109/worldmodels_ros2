"""The LiDAR forecast on your own recording, in RViz. Nothing to train.

    ros2 launch world_model_viz lidar_forecast_bag.launch.py bag:=my_run

The bag needs a 3D LiDAR (PointCloud2), where it is on the robot (/tf_static), and how the
robot moves (nav_msgs/Odometry, or TF from a fixed frame). Topics, frames and the height
of the ground are found in the bag; name one only if the wrong one is picked.
"""
import os
import shutil
import sys
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction,
                            TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from world_model_viz.bag_setup import lidar_rviz_config, read_lidar_bag

ARGS = {
    "bag": (None, "rosbag2 to play"),
    "lidar": ("", "PointCloud2 topic (default: found by type)"),
    "odom": ("", "Odometry topic (default: found by type; not used if the bag's TF has the motion)"),
    "base_frame": ("", "robot frame (default: the odometry's child_frame_id, or base_link)"),
    "fixed_frame": ("", "frame that does not move with the robot (default: the odometry's, or odom)"),
    "ground_z": ("", "ground height in base_frame (default: measured)"),
    "min_range": ("0.3", "points closer to base_frame than this are the robot itself (m)"),
    "change_rate": ("0.3", "how often people stop, turn or set off (1/s); 0.0: never"),
    "start": ("0.0", "seconds to skip at the start of the bag"),
    "rate": ("1.0", "playback speed"),
    "loop": ("true", ""),
    "rviz": ("true", ""),
}


def setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    yes = {k: a[k].lower() in ("true", "1", "yes") for k in ("loop", "rviz")}
    path = os.path.abspath(os.path.expanduser(a["bag"]))
    bag = read_lidar_bag(path, a["lidar"], a["odom"], a["base_frame"], a["fixed_frame"])
    if a["ground_z"]:
        bag["ground_z"] = float(a["ground_z"])
    elif bag["ground_z"] is None:
        raise RuntimeError("the LiDAR sees too little ground near the robot to measure its height: pass "
                           f"ground_z:=... (m, in '{bag['base']}'; negative if that frame is above the ground)")
    base, ground = bag["base"], bag["base"] + "_ground"

    tmp = tempfile.mkdtemp(prefix="lidar_forecast_bag_")
    share = get_package_share_directory("world_model_viz")
    rviz = os.path.join(tmp, "lidar_forecast.rviz")
    with open(os.path.join(share, "rviz", "lidar_forecast.rviz")) as f:
        config = lidar_rviz_config(f.read(), bag["lidar"], ground, bag["fixed"])
    with open(rviz, "w") as f:
        f.write(config)

    # the bag's clock: when the bag starts over, TF and RViz must forget the last round
    sim = {"use_sim_time": True}
    # run ros2 with the interpreter of this launch, whatever python3 is in PATH
    ros2 = [sys.executable, shutil.which("ros2") or "ros2"]
    topics = [t for t in (bag["lidar"], bag["odom"], *bag["tf"]) if t]
    play = ros2 + ["bag", "play", path, "--clock", "100", "--rate", a["rate"], "--start-offset", a["start"],
                   "--topics", *topics, "--disable-keyboard-controls"]
    static = {**bag["static"], (base, ground): [0.0, 0.0, bag["ground_z"], 0.0, 0.0, 0.0, 1.0]}
    actions = [
        LogInfo(msg=f"LiDAR {bag['lidar']}, motion from {bag['odom'] or 'TF'}, robot '{base}' in "
                    f"'{bag['fixed']}', ground at z = {bag['ground_z']:.2f} m"),
        Node(package="world_model_viz", executable="bag_tf_node", output="screen",
             remappings=[("odom", bag["odom"] or "odometry_not_used")],
             parameters=[sim, {"parents": [p for p, _ in static], "children": [c for _, c in static],
                               "poses": [float(v) for pose in static.values() for v in pose],
                               "fixed_frame": bag["fixed"], "base_frame": base}]),
        Node(package="world_model_runtime", executable="lidar_forecast_node", output="screen",
             remappings=[("points", bag["lidar"])],
             parameters=[sim, {"occupancy_frame": ground, "fixed_frame": bag["fixed"],
                               "min_range": float(a["min_range"]), "change_rate": float(a["change_rate"])}]),
        Node(package="world_model_viz", executable="occupancy_marker_node", name="world_model_viz",
             output="screen", parameters=[sim, {"frame_id": ground, "threshold": 3, "min_alpha": 0.0}]),
        TimerAction(period=3.0, actions=[ExecuteProcess(
            cmd=play + (["--loop"] if yes["loop"] else []), output="screen")]),
    ]
    if yes["rviz"]:
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="screen",
                            arguments=["-d", rviz], parameters=[sim]))
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [DeclareLaunchArgument(k, description=d, **({} if v is None else {"default_value": v}))
         for k, (v, d) in ARGS.items()] + [OpaqueFunction(function=setup)])
