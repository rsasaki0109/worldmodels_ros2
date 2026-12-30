"""Cut a short clip out of a Gazebo recording for the occupancy demo (NOT in CI).

Writes ``world_model_viz/demo/gz_crossing``, which
``world_model_viz/launch/occupancy_demo.launch.py`` plays: the camera frames
as raw images (playing them needs no image_transport plugin), the ego input as
``/cmd_vel``, the LiDAR scan nearest to each frame (only to compare the
predictions with) and the camera mount. Needs ROS 2 (rosbag2_py) and
``pip install rosbags pillow``.

    python3 world_model_py/test/build_occupancy_demo_bag.py --bag /data/gz/run0 --start 174

Take the clip from a bag the head was not trained on. The bundled head
(``world_model_viz/demo/occupancy_head_gz.npz``) was trained on run1 and run3,
with run2 for validation and run0 held out:

    python3 world_model_py/test/train_occupancy_head.py --data rosbag \\
        --bags /data/gz/run0 /data/gz/run1 /data/gz/run2 /data/gz/run3 \\
        --encoder pixels --camera-stride 1 --prev-offsets 1,2,4 --sample-stride 2
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import rosbag2_py
from geometry_msgs.msg import TransformStamped, Twist
from rclpy.serialization import serialize_message
from rosbag2_py._storage import QoS
from sensor_msgs.msg import Image, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

from world_model_py.occupancy_labels import BevGrid
from world_model_py.rosbag_occ import BagOccupancy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                   "world_model_viz", "demo", "gz_crossing")
TOPICS = {"/camera/image_raw": "sensor_msgs/msg/Image", "/cmd_vel": "geometry_msgs/msg/Twist",
          "/lidar/points": "sensor_msgs/msg/PointCloud2", "/tf_static": "tf2_msgs/msg/TFMessage"}


def _header(msg, t: int, frame: str):
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(t // 10**9), int(t % 10**9)
    msg.header.frame_id = frame
    return msg


def _image(t: int, rgb: np.ndarray) -> Image:
    m = _header(Image(), t, "camera_optical")
    m.height, m.width = rgb.shape[:2]
    m.encoding, m.step = "rgb8", 3 * m.width
    m.data = rgb.tobytes()
    return m


def _cloud(t: int, xyz: np.ndarray) -> PointCloud2:
    m = _header(PointCloud2(), t, "base_link")
    m.height, m.width = 1, len(xyz)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate("xyz")]
    m.point_step, m.row_step, m.is_dense = 12, 12 * len(xyz), True
    m.data = np.round(xyz, 2).astype("<f4").tobytes()      # 1 cm: compresses better
    return m


def _camera_mount(t: int, T: np.ndarray) -> TFMessage:
    m = _header(TransformStamped(), t, "base_link")
    m.child_frame_id = "camera_optical"
    tr, q = m.transform.translation, m.transform.rotation
    tr.x, tr.y, tr.z = (float(v) for v in T[:3, 3])
    R = T[:3, :3]
    q.w = float(np.sqrt(1.0 + np.trace(R)) / 2.0)          # 0.5 for an optical frame
    q.x, q.y, q.z = (float(v) / (4.0 * q.w) for v in
                     (R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]))
    return TFMessage(transforms=[m])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="s after the first camera frame")
    ap.add_argument("--duration", type=float, default=20.0, help="s")
    ap.add_argument("--camera-stride", type=int, default=1, help="as in train_occupancy_head.py")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    bag = BagOccupancy(args.bag, BevGrid(48, 48, 0.25, (0.0, -6.0)), horizon=4, dt=0.5,
                       camera_stride=args.camera_stride)
    t = (bag.times - bag.times[0]) * 1e-9
    keep = np.nonzero((t >= args.start) & (t < args.start + args.duration))[0]

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=args.out, storage_id="mcap",
                                          storage_preset_profile="zstd_small"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    for i, (name, typ) in enumerate(TOPICS.items()):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=i, name=name, type=typ, serialization_format="cdr",
            offered_qos_profiles=[QoS(1).transient_local()] if name == "/tf_static" else []))
    write = lambda topic, msg, at: writer.write(topic, serialize_message(msg), int(at))

    first = int(bag.times[keep[0]])
    write("/tf_static", _camera_mount(first, bag.T_base_cam), first)
    for i in keep:
        at = int(bag.times[i])
        speed, yaw_rate = bag.ego_command(i)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(speed), float(yaw_rate)
        write("/cmd_vel", cmd, at)
        k = int(np.abs(bag._scan_t - at).argmin())
        world = np.c_[bag._scan_obs[k], np.ones(len(bag._scan_obs[k]))]
        xyz = (np.linalg.inv(bag.ego_pose(i)) @ world.T).T[:, :3]
        write("/lidar/points", _cloud(at, xyz[(xyz[:, 0] > 0) & (np.abs(xyz[:, 1]) < 7) & (xyz[:, 0] < 13)]), at)
        # after its /cmd_vel, so the head sees the matching ego input
        write("/camera/image_raw", _image(at, bag.frames[i]), at + 5_000_000)
    del writer
    size = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out))
    print(f"wrote {os.path.normpath(args.out)}: {len(keep)} frames, {size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
