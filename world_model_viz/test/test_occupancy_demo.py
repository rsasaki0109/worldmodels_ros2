"""occupancy_demo.launch.py and occupancy_bag.launch.py, headless: a recording and a
head give predictions, and the predictions agree with the LiDAR."""
import io
import math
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
DEMO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo")


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def write_foreign_bag(out):
    """The bundled clip as another robot would record it: JPEG images, odometry with
    an empty twist instead of /cmd_vel, best-effort LiDAR, other names, and
    /tf_static without its QoS."""
    import rosbag2_py
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from PIL import Image as Pil
    from rclpy.serialization import deserialize_message, serialize_message
    from rosbag2_py._storage import QoS
    from sensor_msgs.msg import CompressedImage, Image

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=os.path.join(DEMO, "gz_crossing"), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    names = {"/tf_static": ("/tf_static", "tf2_msgs/msg/TFMessage"),
             "/lidar/points": ("/velodyne_points", "sensor_msgs/msg/PointCloud2"),
             "/camera/image_raw": ("/front/rgb/compressed", "sensor_msgs/msg/CompressedImage"),
             "/cmd_vel": ("/state/odometry", "nav_msgs/msg/Odometry")}
    for i, (name, kind) in enumerate(names.values()):
        qos = [QoS(5).best_effort()] if "velodyne" in name else []
        writer.create_topic(rosbag2_py.TopicMetadata(i, name, kind, "cdr", qos))
    x = y = yaw = 0.0
    last = None
    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topic == "/camera/image_raw":
            m = deserialize_message(raw, Image)
            buf = io.BytesIO()
            Pil.fromarray(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)).save(
                buf, "JPEG", quality=95)
            raw = serialize_message(CompressedImage(header=m.header, format="jpeg", data=buf.getvalue()))
        elif topic == "/cmd_vel":
            cmd = deserialize_message(raw, Twist)
            dt = (t - last) * 1e-9 if last else 0.0
            last = t
            x, y = x + cmd.linear.x * dt * math.cos(yaw), y + cmd.linear.x * dt * math.sin(yaw)
            yaw += cmd.angular.z * dt
            m = Odometry(child_frame_id="base_link")
            m.header.frame_id = "odom"
            m.header.stamp.sec, m.header.stamp.nanosec = t // 10**9, t % 10**9
            m.pose.pose.position.x, m.pose.pose.position.y = x, y
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            raw = serialize_message(m)
        writer.write(names[topic][0], raw, t)


@pytest.mark.parametrize("which", ["demo", "bag"])
def test_occupancy_launch(which, tmp_path):
    frame, lidar = "base_link", "/lidar/points"
    args = ["occupancy_demo.launch.py"]
    if which == "bag":
        frame, lidar = "base_link_ground", "/velodyne_points"
        write_foreign_bag(str(tmp_path / "run"))
        args = ["occupancy_bag.launch.py", f"bag:={tmp_path / 'run'}",
                "head:=" + os.path.join(DEMO, "occupancy_head_gz.npz")]
    env = {**os.environ, "ROS_DOMAIN_ID": str(100 + os.getpid() % 100)}
    os.environ["ROS_DOMAIN_ID"] = env["ROS_DOMAIN_ID"]
    rclpy.init()
    node = rclpy.create_node("tester")
    grids, clouds = {}, {}
    node.create_subscription(FutureOccupancy, "/world_model_runtime/future_occupancy",
                             lambda m: grids.setdefault(stamp(m), m), 50)
    node.create_subscription(PointCloud2, lidar, lambda m: clouds.setdefault(stamp(m), m),
                             rclpy.qos.qos_profile_sensor_data)
    launch = subprocess.Popen(
        [sys.executable, shutil.which("ros2"), "launch", "world_model_viz", *args, "rviz:=false"], env=env, start_new_session=True)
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
        assert msg.header.frame_id == frame and cloud.header.frame_id == "base_link"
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
