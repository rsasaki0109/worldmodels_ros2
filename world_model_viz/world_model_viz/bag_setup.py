"""What occupancy_bag.launch.py works out by itself: topics, frames, head settings."""
from __future__ import annotations

import os
import re

import numpy as np

IMAGE_TYPES = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image")
LIDAR_TYPES = ("sensor_msgs/msg/PointCloud2",)
ODOM_TYPES = ("nav_msgs/msg/Odometry",)


def pick(topics: dict, types, arg: str, given: str = "", prefer=()) -> str:
    """The topic to use from ``topics`` {name: (type, count)}: the one ``given``, else
    one whose name holds a ``prefer`` word, else the one with most messages. Same
    choice as the training script (world_model_py/rosbag_occ.py)."""
    found = {n: c for n, (t, c) in topics.items() if t in types and c}
    listing = ", ".join(sorted(found)) or "none"
    if given:
        if given not in found:
            raise RuntimeError(f"{arg}:={given} is not a usable topic of this bag "
                               f"({' or '.join(types)}). Candidates: {listing}")
        return given
    if not found:
        raise RuntimeError(f"the bag has no messages of type {' or '.join(types)}. Topics: "
                           + ", ".join(f"{n} [{t}]" for n, (t, _) in sorted(topics.items())))
    for word in prefer:
        for name in found:
            if word in name.lower():
                return name
    return max(found, key=found.get)


def read_bag(path: str, image: str = "", lidar: str = "", odom: str = "", base: str = "") -> dict:
    """Topics and base frame of a rosbag2."""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    if path.endswith(".bag"):
        raise RuntimeError(f"{path} is a ROS 1 bag, which ros2 bag cannot play. Convert it: "
                           "pip install rosbags && rosbags-convert --src in.bag --dst out")
    if not os.path.exists(path):
        raise RuntimeError(f"no bag at {path}")
    meta = rosbag2_py.Info().read_metadata(path, "")
    topics = {t.topic_metadata.name: (t.topic_metadata.type, t.message_count)
              for t in meta.topics_with_message_count}
    out = {
        "image": pick(topics, IMAGE_TYPES, "image", image, ("rgb", "color", "image")),
        "odom": pick(topics, ODOM_TYPES, "odom", odom, ("odom",)),
    }
    out["image_type"] = topics[out["image"]][0]
    try:                         # only shown, so the bag need not have one
        out["lidar"] = pick(topics, LIDAR_TYPES, "lidar", lidar, ("velodyne", "lidar", "points"))
    except RuntimeError:
        if lidar:
            raise
        out["lidar"] = ""
    out["tf"] = [n for n, (t, _) in topics.items() if t == "tf2_msgs/msg/TFMessage"]
    if not base:
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=meta.storage_identifier),
                    rosbag2_py.ConverterOptions("", ""))
        reader.set_filter(rosbag2_py.StorageFilter(topics=[out["odom"]]))
        base = deserialize_message(reader.read_next()[1], Odometry).child_frame_id.lstrip("/")
        if not base:
            raise RuntimeError(f"{out['odom']} has no child_frame_id: pass base_frame:=...")
    out["base"] = base
    return out


def read_head(path: str, model_id: str = "pixels") -> dict:
    """Settings of a trained head that the nodes around it need."""
    if not os.path.isfile(path):
        raise RuntimeError(f"no trained head at '{path}' (an occupancy_head_*.npz)")
    with np.load(path) as z:
        channels = len(z["ch_mu"])
        if channels != 3 and model_id == "pixels":
            raise RuntimeError(f"{path} was trained on a JEPA ({channels} channels), not on pixels: "
                               "pass its weights with model_id:=FILE.gguf")
        rows, cols = (int(v) for v in z["grid_shape"])
        res = float(z["resolution"])
        return {
            "image_width": int(z["camera_size"][0]),
            "frame_dt": float(z["frame_dt"]) if "frame_dt" in z else 0.0,
            "ground_z": float(z["ground_z"]) if "ground_z" in z else 0.0,
            "size": (cols * res, rows * res),
            "origin": tuple(float(v) for v in z["origin"]),
        }


def rviz_config(text: str, image: str, lidar: str, base: str, ground: str, head: dict) -> str:
    """rviz/occupancy.rviz for another robot and grid size."""
    length, width = head["size"]
    big = max(length, width)
    cx, cy = head["origin"][0] + length / 2, head["origin"][1] + width / 2
    text = text.replace("/lidar/points", lidar or "/no_lidar_in_this_bag")
    text = text.replace("/camera/image_raw", image)
    # bags often hold best-effort sensors, which a reliable subscriber never hears
    text = text.replace("Reliability Policy: Reliable", "Reliability Policy: Best Effort")
    text = text.replace("base_link", base)
    text = text.replace(f"Reference Frame: {base}", f"Reference Frame: {ground}", 1)     # the grid
    text = re.sub(r"Plane Cell Count: \d+", f"Plane Cell Count: {round(big)}", text)
    text = re.sub(r"(Offset:\n\s+X: )\S+(\n\s+Y: )\S+", rf"\g<1>{cx:g}\g<2>{cy:g}", text)
    text = re.sub(r"Distance: \S+", f"Distance: {13 * big / 12:g}", text)
    return re.sub(r"(Focal Point:\n\s+X: )\S+(\n\s+Y: )\S+", rf"\g<1>{cx * 5 / 6:g}\g<2>{cy:g}", text)
