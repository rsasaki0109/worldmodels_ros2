"""Topic choice, head settings, RViz config and conversions of occupancy_bag.launch.py."""
import math
import os

import numpy as np
import pytest
import yaml
from sensor_msgs.msg import Image

from world_model_viz.bag_adapter_node import ego_motion, to_rgb
from world_model_viz.bag_setup import IMAGE_TYPES, pick, read_head, rviz_config

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = os.path.join(HERE, "..", "demo", "occupancy_head_gz.npz")
RAW, JPG = "sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"


def test_pick_topic():
    topics = {"/depth/raw": (RAW, 90), "/cam/color/compressed": (JPG, 50), "/color/unused": (RAW, 0),
              "/odom": ("nav_msgs/msg/Odometry", 9)}
    assert pick(topics, IMAGE_TYPES, "image", prefer=("rgb", "color")) == "/cam/color/compressed"
    assert pick(topics, IMAGE_TYPES, "image") == "/depth/raw"            # most messages
    assert pick(topics, IMAGE_TYPES, "image", "/depth/raw", ("color",)) == "/depth/raw"
    with pytest.raises(RuntimeError, match="image:=/nope.*/cam/color/compressed"):
        pick(topics, IMAGE_TYPES, "image", "/nope")
    with pytest.raises(RuntimeError, match="PointCloud2.*/odom"):
        pick(topics, ("sensor_msgs/msg/PointCloud2",), "lidar")


def test_read_head(tmp_path):
    head = read_head(HEAD)
    assert head["frame_dt"] == pytest.approx(0.1, abs=0.01) and head["ground_z"] == 0.0
    assert head["size"] == (12.0, 12.0) and head["image_width"] == 448
    with np.load(HEAD) as z:
        np.savez(tmp_path / "jepa.npz", **{**z, "ch_mu": np.zeros(384), "ground_z": -0.5})
    with pytest.raises(RuntimeError, match="model_id"):
        read_head(str(tmp_path / "jepa.npz"))
    assert read_head(str(tmp_path / "jepa.npz"), "x.gguf")["ground_z"] == -0.5


def test_rviz_config():
    with open(os.path.join(HERE, "..", "rviz", "occupancy.rviz")) as f:
        text = f.read()
    head = {"size": (24.0, 24.0), "origin": (0.0, -12.0)}
    vm = yaml.safe_load(rviz_config(text, "/a/image", "/velodyne", "body", "body_ground", head))[
        "Visualization Manager"]
    d = {x["Name"]: x for x in vm["Displays"]}
    assert vm["Global Options"]["Fixed Frame"] == "body"
    assert d["Grid"]["Reference Frame"] == "body_ground" and d["Robot"]["Reference Frame"] == "body"
    assert d["Grid"]["Plane Cell Count"] == 24 and d["Grid"]["Offset"] == {"X": 12, "Y": 0, "Z": 0}
    lidar = d["LiDAR (not an input)"]["Topic"]
    assert lidar["Value"] == "/velodyne" and lidar["Reliability Policy"] == "Best Effort"
    assert d["Camera"]["Topic"]["Value"] == "/a/image"
    view = vm["Views"]["Current"]
    assert view["Distance"] == 26 and view["Focal Point"] == {"X": 10, "Y": 0, "Z": 0}


def test_to_rgb():
    px = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    padded = np.concatenate([px.reshape(2, 12), np.zeros((2, 4), np.uint8)], 1)
    msg = Image(height=2, width=4, encoding="bgr8", step=16, data=padded.tobytes())
    np.testing.assert_array_equal(to_rgb(msg), px[:, :, ::-1])
    msg.encoding = "16UC1"
    assert to_rgb(msg) is None


def test_ego_motion():
    # driving along +y while facing +y, turning across the +-pi wrap
    assert ego_motion((0.0, 1.0, 1.0, math.pi / 2), (0.5, 1.0, 2.0, math.pi / 2)) == pytest.approx((2, 0))
    assert ego_motion((0.0, 0, 0, 3.1), (0.1, 0, 0, -3.1))[1] == pytest.approx((2 * math.pi - 6.2) / 0.1)
