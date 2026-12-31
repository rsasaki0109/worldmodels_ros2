"""lidar_forecast_node over real topics: a walking person seen from a moving robot."""
import math
import os
import subprocess
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster

from world_model_msgs.msg import FutureOccupancy

NODE = os.environ["LIDAR_FORECAST_NODE"]
MOUNT = (0.1, 0.0, 0.5, math.pi)           # base_link -> lidar: x, y, z, yaw (it looks backwards)


def tf(parent, child, t, x, y, z, yaw):
    m = TransformStamped()
    m.header.frame_id, m.child_frame_id = parent, child
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = x, y, z
    m.transform.rotation.z, m.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def robot(t):
    return 0.5 * t, 0.0, 0.3 * t           # x, y, yaw in odom


def person(t):
    return 4.0, -1.5 + 1.0 * t


def into(points, x, y, z, yaw):
    """parent-frame points in a child frame mounted at (x, y, z, yaw)"""
    p = points - [x, y, z]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]], 1)


def cloud(t, stamp=None):
    stamp = t if stamp is None else stamp
    a = np.linspace(0, 2 * np.pi, 40)
    body = [np.stack([person(t)[0] + .25 * np.cos(a), person(t)[1] + .25 * np.sin(a), 0 * a + h], 1)
            for h in (0.5, 1.0, 1.5)]
    g = np.linspace(-6, 6, 60)
    ground = np.stack([*(v.ravel() for v in np.meshgrid(g, g)), np.zeros(3600)], 1)
    ceiling = ground + [0, 0, 2.5]
    x, y, yaw = robot(t)
    base = into(np.concatenate(body + [ground, ceiling]), x, y, 0.0, yaw)
    own = np.array([[0.1, 0.1, 0.6]])      # a part of the robot
    p = into(np.concatenate([base, own]), *MOUNT)
    p = np.concatenate([p, [[np.nan] * 3]]).astype("<f4")
    m = PointCloud2()
    m.header.frame_id = "lidar"
    m.header.stamp.sec, m.header.stamp.nanosec = int(stamp), int(round((stamp % 1) * 1e9))
    m.height, m.width, m.point_step = 1, len(p), 16
    m.row_step = 16 * len(p)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate("xyz")]
    m.data = np.pad(p, ((0, 0), (0, 1))).tobytes()
    return m


@pytest.fixture
def ros():
    rclpy.init()
    node = rclpy.create_node("tester")
    got = []
    node.create_subscription(FutureOccupancy, "/world_model_runtime/future_occupancy", got.append, 10)
    pub = node.create_publisher(PointCloud2, "/points", qos_profile_sensor_data)
    tfs = node.create_publisher(TFMessage, "/tf", 10)
    static = StaticTransformBroadcaster(node)
    static.sendTransform(tf("base_link", "lidar", 0.0, *MOUNT))
    proc = subprocess.Popen([NODE])

    def wait(cond, timeout=20.0):
        end = time.time() + timeout
        while not cond() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        return cond()

    assert wait(lambda: pub.get_subscription_count() and tfs.get_subscription_count()
                and node.count_publishers("/world_model_runtime/future_occupancy"))
    wait(lambda: False, 0.5)
    yield pub, tfs, got, wait, proc
    proc.terminate()
    proc.wait(10)
    node.destroy_node()
    rclpy.shutdown()


def test_walking_person_from_a_moving_robot(ros):
    pub, tfs, got, wait, proc = ros
    for k in range(10):
        t = 100.0 + k * 0.1
        pub.publish(cloud(t - 100.0, t))
        # the transform comes after the scan, as on a real robot
        wait(lambda: False, 0.03)
        x, y, yaw = robot(t - 100.0)
        tfs.publish(TFMessage(transforms=[tf("odom", "base_link", t, x, y, 0.0, yaw)]))
        assert wait(lambda: len(got) > k, 5.0), f"no forecast for scan {k}"
    msg = got[-1]
    assert msg.header.frame_id == "base_link" and msg.dt == 0.5 and len(msg.grids) == 4
    assert msg.header.stamp.sec == 100 and abs(msg.header.stamp.nanosec - 9e8) < 1e3
    t = 0.9
    x, y, yaw = robot(t)
    for s, g in enumerate(msg.grids):
        a = np.array(g.data).reshape(g.info.height, g.info.width)
        assert set(np.unique(a)) == {0, 100}     # no ground, ceiling or robot anywhere
        j, i = np.nonzero(a)
        o = g.info.origin.position
        cells = np.stack([o.x + (i + .5) * g.info.resolution, o.y + (j + .5) * g.info.resolution], 1)
        px, py = person(t + 0.5 * (s + 1))
        want = into(np.array([[px, py, 0.0]]), x, y, 0.0, yaw)[0, :2]
        assert np.linalg.norm(cells.mean(0) - want) < 0.3
        assert np.linalg.norm(cells - want, axis=1).max() < 0.8
    assert proc.poll() is None


def test_ignores_a_cloud_without_xyz(ros):
    pub, tfs, got, wait, proc = ros
    tfs.publish(TFMessage(transforms=[tf("odom", "base_link", 5.0, 0.0, 0.0, 0.0, 0.0)]))
    m = cloud(5.0)
    m.fields = m.fields[:2]
    pub.publish(m)
    wait(lambda: False, 1.0)
    assert not got and proc.poll() is None
    pub.publish(cloud(5.0))
    assert wait(lambda: got, 5.0)
