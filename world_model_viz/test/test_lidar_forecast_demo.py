"""lidar_forecast_demo.launch.py and lidar_forecast_bag.launch.py, headless: predictions fit the walls and people that the LiDAR sees,
also after the recording has started over."""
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


DEMO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo", "gz_walkers")


def write_foreign_bag(out):
    """The bundled clip as another robot would record it: odometry instead of TF, the
    robot frame 0.4 m above the ground, other names, and /tf_static only at the start."""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message, serialize_message
    from rosbag2_py._storage import QoS
    from tf2_msgs.msg import TFMessage

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=DEMO, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=out, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for i, (name, kind, qos) in enumerate((
            ("/tf_static", "tf2_msgs/msg/TFMessage", []), ("/state/odometry", "nav_msgs/msg/Odometry", []),
            ("/velodyne_points", "sensor_msgs/msg/PointCloud2", [QoS(5).best_effort()]))):
        writer.create_topic(rosbag2_py.TopicMetadata(i, name, kind, "cdr", qos))
    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topic == "/lidar/points":
            m = deserialize_message(raw, PointCloud2)
            m.header.frame_id = "velo"
            writer.write("/velodyne_points", serialize_message(m), t)
            continue
        m = deserialize_message(raw, TFMessage)
        x = m.transforms[0]
        if topic == "/tf_static":
            x.header.frame_id, x.child_frame_id = "body", "velo"
            x.transform.translation.z -= 0.4
            writer.write(topic, serialize_message(m), t)
        else:
            o = Odometry(child_frame_id="body")
            o.header.frame_id, o.header.stamp = "world", x.header.stamp
            p = x.transform.translation
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = p.x, p.y, 0.4
            o.pose.pose.orientation = x.transform.rotation
            writer.write("/state/odometry", serialize_message(o), t)


@pytest.mark.parametrize("which", ["demo", "bag"])
def test_lidar_forecast(which, tmp_path):
    frame, lidar, args = "base_link", "/lidar/points", ["lidar_forecast_demo.launch.py"]
    if which == "bag":
        frame, lidar = "body_ground", "/velodyne_points"
        write_foreign_bag(str(tmp_path / "run"))
        args = ["lidar_forecast_bag.launch.py", f"bag:={tmp_path / 'run'}", "start:=6"]
    env = {**os.environ, "ROS_DOMAIN_ID": str(100 + (os.getpid() + 37) % 100)}
    os.environ["ROS_DOMAIN_ID"] = env["ROS_DOMAIN_ID"]
    rclpy.init()
    node = rclpy.create_node("tester")
    grids, clouds = [], {}

    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    node.create_subscription(FutureOccupancy, "/world_model_runtime/future_occupancy",
                             lambda m: grids.append((stamp(m), m)), 50)
    node.create_subscription(PointCloud2, lidar, lambda m: clouds.setdefault(stamp(m), m),
                             rclpy.qos.qos_profile_sensor_data)
    launch = subprocess.Popen(
        [sys.executable, shutil.which("ros2"), "launch", "world_model_viz", *args,
         "rviz:=false", "rate:=2.0"], env=env, start_new_session=True)

    def restart():      # index of the first grid of the second round
        return next((k for k in range(1, len(grids)) if grids[k][0] < grids[k - 1][0] - 5), None)

    try:
        end = time.time() + 90
        while time.time() < end and (restart() is None or len(grids) < restart() + 30):
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
        node.destroy_node()
        rclpy.shutdown()

    again = restart()
    assert again is not None and len(grids) >= again + 30, f"{len(grids)} grids, restart at {again}"
    times = np.array(sorted(clouds))
    for part in (grids[:again], grids[again:]):
        hit = total = between = 0
        for t, msg in part:
            assert msg.header.frame_id == frame and len(msg.grids) == 4
            g = msg.grids[0]
            p = np.asarray(g.data).reshape(g.info.height, g.info.width)
            between += ((p > 0) & (p < 100)).sum()
            k = np.abs(times - t).argmin()
            xyz = np.frombuffer(bytes(clouds[times[k]].data), "<f4").reshape(-1, 3)
            xyz = xyz[xyz[:, 2] > -0.3]                     # above the ground, 0.65 m below the LiDAR
            i = np.floor((xyz[:, 1] - g.info.origin.position.y) / g.info.resolution).astype(int)
            j = np.floor((xyz[:, 0] - g.info.origin.position.x) / g.info.resolution).astype(int)
            ok = (i >= 0) & (i < g.info.height) & (j >= 0) & (j < g.info.width)
            hit += (p[i[ok], j[ok]] >= 50).sum()
            total += ok.sum()
        print(f"{len(part)} grids, {hit / total:.2f} of the LiDAR points in predicted cells")
        assert total > 1000 and hit / total > 0.6           # mostly walls and crates
        assert between > 0                                  # probabilities, not only 0 and 100
