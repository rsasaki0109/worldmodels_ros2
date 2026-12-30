"""Your own recording and trained head, in RViz.

    ros2 launch world_model_viz occupancy_bag.launch.py bag:=my_run head:=occupancy_head_pixels.npz

Topics, the base frame, the image size and the frame spacing are read from the bag
and the head; name a topic only if the wrong one is picked. The bag needs a camera
(Image or CompressedImage) and nav_msgs/Odometry. A LiDAR is only shown.
"""
import os
import shutil
import sys
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction,
                            TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from world_model_viz.bag_setup import read_bag, read_head, rviz_config

ARGS = {
    "bag": (None, "rosbag2 to play"),
    "head": (None, "trained occupancy head (.npz)"),
    "model_id": ("pixels", "encoder the head was trained on: pixels, or a JEPA .gguf file"),
    "image": ("", "camera topic (default: found by type)"),
    "lidar": ("", "PointCloud2 topic to show (default: found by type)"),
    "odom": ("", "Odometry topic (default: found by type)"),
    "base_frame": ("", "robot frame (default: the odometry's child_frame_id)"),
    "ground_z": ("", "ground height in base_frame, for the display (default: from the head)"),
    "rate": ("1.0", "playback speed"),
    "loop": ("true", ""),
    "rviz": ("true", ""),
}


def path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    yes = {k: a[k].lower() in ("true", "1", "yes") for k in ("loop", "rviz")}
    bag = read_bag(path(a["bag"]), a["image"], a["lidar"], a["odom"], a["base_frame"])
    model_id = a["model_id"] if a["model_id"] == "pixels" else path(a["model_id"])
    head = read_head(path(a["head"]), model_id)
    ground_z = float(a["ground_z"] or head["ground_z"])
    base, ground = bag["base"], bag["base"] + "_ground"

    tmp = tempfile.mkdtemp(prefix="occupancy_bag_")
    share = get_package_share_directory("world_model_viz")
    rviz, qos = os.path.join(tmp, "occupancy.rviz"), os.path.join(tmp, "qos.yaml")
    with open(os.path.join(share, "rviz", "occupancy.rviz")) as f:
        config = rviz_config(f.read(), "/bag_adapter/image", bag["lidar"], base, ground, head)
    with open(rviz, "w") as f:
        f.write(config)
    # some converters lose this, and then no transform arrives
    with open(qos, "w") as f:
        yaml.safe_dump({"/tf_static": {"durability": "transient_local", "reliability": "reliable",
                                       "history": "keep_last", "depth": 100}}, f)

    # run ros2 with the interpreter of this launch, whatever python3 is in PATH
    ros2 = [sys.executable, shutil.which("ros2") or "ros2"]
    topics = [t for t in (bag["image"], bag["odom"], bag["lidar"], *bag["tf"]) if t]
    play = ros2 + ["bag", "play", path(a["bag"]), "--rate", a["rate"], "--topics", *topics,
                   "--qos-profile-overrides-path", qos, "--disable-keyboard-controls"]
    actions = [
        LogInfo(msg=f"image {bag['image']}, odometry {bag['odom']}, LiDAR {bag['lidar'] or '(none)'}, "
                    f"base frame {base}, ground at z = {ground_z:.2f} m"),
        Node(package="world_model_viz", executable="bag_adapter_node", name="bag_adapter", output="screen",
             remappings=[("image", bag["image"]), ("odom", bag["odom"])],
             parameters=[{"image_width": head["image_width"],
                          "motion_window": head["frame_dt"] or 0.3,
                          "compressed": bag["image_type"].endswith("CompressedImage")}]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="ground_frame",
             arguments=["--z", str(ground_z), "--frame-id", base, "--child-frame-id", ground]),
        Node(package="world_model_runtime", executable="occupancy_node", output="screen",
             remappings=[("image", "/bag_adapter/image"), ("cmd_vel", "/bag_adapter/cmd_vel")],
             parameters=[{"occupancy_head": path(a["head"]), "model_id": model_id,
                          "occupancy_frame": ground,
                          # the frame spacing the head was trained at, less some jitter
                          "min_period": 0.9 * head["frame_dt"]}]),
        Node(package="world_model_viz", executable="occupancy_marker_node", name="world_model_viz",
             output="screen", parameters=[{"frame_id": ground, "threshold": 50}]),
        TimerAction(period=3.0, actions=[ExecuteProcess(
            cmd=play + (["--loop"] if yes["loop"] else []), output="screen")]),
    ]
    if yes["rviz"]:
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="screen",
                            arguments=["-d", rviz]))
    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [DeclareLaunchArgument(k, description=d, **({} if v is None else {"default_value": v}))
         for k, (v, d) in ARGS.items()] + [OpaqueFunction(function=setup)])
