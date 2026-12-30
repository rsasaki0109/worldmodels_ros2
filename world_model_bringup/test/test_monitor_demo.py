"""monitor_demo.launch.py: the synthetic camera reaches the monitor."""
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

rclpy = pytest.importorskip("rclpy")
from std_msgs.msg import Bool, Float32  # noqa: E402


def test_monitor_demo_publishes():
    os.environ["ROS_DOMAIN_ID"] = str(1 + os.getpid() % 100)
    launch = subprocess.Popen(
        [sys.executable, shutil.which("ros2"), "launch", "world_model_bringup",
         "monitor_demo.launch.py"], start_new_session=True)
    got = {"surprise": 0, "anomaly": 0}
    rclpy.init()
    try:
        node = rclpy.create_node("monitor_demo_test")

        def count(key):
            return lambda _msg: got.__setitem__(key, got[key] + 1)

        node.create_subscription(Float32, "/world_model_monitor/surprise", count("surprise"), 10)
        node.create_subscription(Bool, "/world_model_monitor/anomaly", count("anomaly"), 10)
        end = time.monotonic() + 40
        while time.monotonic() < end and min(got.values()) < 5:
            rclpy.spin_once(node, timeout_sec=0.2)
        node.destroy_node()
    finally:
        rclpy.shutdown()
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
    assert min(got.values()) >= 5, got
