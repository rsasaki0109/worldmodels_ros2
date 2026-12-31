"""Topic choice, head settings, RViz config and conversions of occupancy_bag.launch.py."""
import math
import os

import numpy as np
import pytest
import yaml
from sensor_msgs.msg import Image

from world_model_viz.bag_adapter_node import ego_motion, to_rgb
from world_model_viz.bag_setup import (IMAGE_TYPES, find_transform, ground_under_robot, lidar_rviz_config,
                                       pick, read_head, read_lidar_bag, rviz_config)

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


def test_lidar_rviz_config():
    with open(os.path.join(HERE, "..", "rviz", "lidar_forecast.rviz")) as f:
        text = f.read()
    vm = yaml.safe_load(lidar_rviz_config(text, "/velodyne", "body_ground", "map"))["Visualization Manager"]
    d = {x["Name"]: x for x in vm["Displays"]}
    assert vm["Global Options"]["Fixed Frame"] == "map"
    assert d["Grid"]["Reference Frame"] == d["Robot"]["Reference Frame"] == "body_ground"
    assert d["Grid"]["Offset"]["X"] == 0 and vm["Views"]["Current"]["Target Frame"] == "body_ground"
    assert d["LiDAR"]["Topic"]["Value"] == "/velodyne"
    assert d["LiDAR"]["Topic"]["Reliability Policy"] == "Best Effort"


def test_find_transform():
    move = np.eye(4)
    move[:3, 3] = [1, 2, 3]
    edges = {("odom", "base"): move, ("base", "mast"): move, ("base", "lidar"): move, ("x", "y"): move}
    np.testing.assert_allclose(find_transform(edges, "odom", "lidar")[:3, 3], [2, 4, 6])
    np.testing.assert_allclose(find_transform(edges, "lidar", "mast")[:3, 3], [0, 0, 0])
    assert find_transform(edges, "odom", "y") is None


def test_ground_under_robot():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-6, 6, (6000, 2))
    ground = np.c_[xy, -0.5 + 0.1 * xy[:, 0] + rng.normal(0, 0.01, 6000)]          # a ramp
    wall = np.c_[rng.uniform(-6, 6, 2000), np.full(2000, 3.0), rng.uniform(-0.5, 2, 2000)]
    height, rough = ground_under_robot(np.r_[ground, wall])
    assert abs(height + 0.5) < 0.08 and rough < 0.05
    assert ground_under_robot(ground[:20]) is None


def test_read_lidar_bag():
    demo = os.path.join(HERE, "..", "demo")
    bag = read_lidar_bag(os.path.join(demo, "gz_walkers"))
    assert (bag["lidar"], bag["odom"], bag["base"], bag["fixed"]) == ("/lidar/points", "", "base_link", "odom")
    assert abs(bag["ground_z"]) < 0.05 and list(bag["static"]) == [("base_link", "lidar")]
    with pytest.raises(RuntimeError, match="how the robot moves.*camera_optical"):
        read_lidar_bag(os.path.join(demo, "gz_crossing"))        # neither odometry nor its TF
    with pytest.raises(RuntimeError, match="ROS 1"):
        read_lidar_bag("run.bag")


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
