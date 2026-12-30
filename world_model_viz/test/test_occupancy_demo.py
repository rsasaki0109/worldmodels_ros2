"""occupancy_demo.launch.py, headless: the bundled recording and head give a
prediction for every frame, and the predictions agree with the LiDAR."""
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import PointCloud2

from world_model_msgs.msg import FutureOccupancy

pytest.importorskip("launch_ros")
FRAMES = 40


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def test_occupancy_demo():
    env = {**os.environ, "ROS_DOMAIN_ID": str(100 + os.getpid() % 100)}
    os.environ["ROS_DOMAIN_ID"] = env["ROS_DOMAIN_ID"]
    rclpy.init()
    node = rclpy.create_node("tester")
    grids, clouds = {}, {}
    node.create_subscription(FutureOccupancy, "/world_model_runtime/future_occupancy",
                             lambda m: grids.setdefault(stamp(m), m), 50)
    node.create_subscription(PointCloud2, "/lidar/points", lambda m: clouds.setdefault(stamp(m), m), 50)
    launch = subprocess.Popen(
        [sys.executable, shutil.which("ros2"), "launch", "world_model_viz", "occupancy_demo.launch.py",
         "rviz:=false"], env=env, start_new_session=True)
    try:
        end = time.time() + 60
        while len(grids) < FRAMES and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
        node.destroy_node()
        rclpy.shutdown()

    assert len(grids) >= FRAMES
    hit = total = 0
    for t in sorted(set(grids) & set(clouds)):
        msg, cloud = grids[t], clouds[t]
        assert msg.header.frame_id == cloud.header.frame_id == "base_link"
        assert len(msg.grids) == 4 and abs(msg.dt - 0.5) < 1e-6
        g = msg.grids[0]
        occ = np.asarray(g.data).reshape(g.info.height, g.info.width) >= 50
        xyz = np.frombuffer(bytes(cloud.data), "<f4").reshape(-1, 3)
        xyz = xyz[(xyz[:, 0] > 2) & (xyz[:, 0] < 9) & (np.abs(xyz[:, 1]) < 0.8 * xyz[:, 0])]
        i = np.floor((xyz[:, 1] - g.info.origin.position.y) / g.info.resolution).astype(int)
        j = np.floor((xyz[:, 0] - g.info.origin.position.x) / g.info.resolution).astype(int)
        ok = (i >= 0) & (i < g.info.height) & (j >= 0) & (j < g.info.width)
        hit += occ[i[ok], j[ok]].sum()
        total += ok.sum()
    print(f"{len(grids)} grids, {hit / total:.2f} of the LiDAR points in predicted cells")
    # walls, crates and people: a head or camera mix-up would leave most outside
    assert total > 1000 and hit / total > 0.5
