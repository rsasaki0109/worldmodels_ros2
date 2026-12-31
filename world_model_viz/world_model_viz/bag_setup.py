"""What occupancy_bag.launch.py and lidar_forecast_bag.launch.py work out by themselves:
topics, frames, ground height, head settings."""
from __future__ import annotations

import math
import os
import re

import numpy as np

IMAGE_TYPES = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image")
SCANS = 20                       # looked at to measure the height of the ground
LIDAR_WORDS = ("velodyne", "lidar", "points")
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


def bag_topics(path: str) -> tuple:
    """(storage id, {topic: (type, message count)}) of a rosbag2."""
    import rosbag2_py

    if path.endswith(".bag"):
        raise RuntimeError(f"{path} is a ROS 1 bag, which ros2 bag cannot play. Convert it: "
                           "pip install rosbags && rosbags-convert --src in.bag --dst out")
    if not os.path.exists(path):
        raise RuntimeError(f"no bag at {path}")
    meta = rosbag2_py.Info().read_metadata(path, "")
    return meta.storage_identifier, {t.topic_metadata.name: (t.topic_metadata.type, t.message_count)
                                     for t in meta.topics_with_message_count}


def read_bag(path: str, image: str = "", lidar: str = "", odom: str = "", base: str = "") -> dict:
    """Topics and base frame of a rosbag2."""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    storage, topics = bag_topics(path)
    out = {
        "image": pick(topics, IMAGE_TYPES, "image", image, ("rgb", "color", "image")),
        "odom": pick(topics, ODOM_TYPES, "odom", odom, ("odom",)),
    }
    out["image_type"] = topics[out["image"]][0]
    try:                         # only shown, so the bag need not have one
        out["lidar"] = pick(topics, LIDAR_TYPES, "lidar", lidar, LIDAR_WORDS)
    except RuntimeError:
        if lidar:
            raise
        out["lidar"] = ""
    out["tf"] = [n for n, (t, _) in topics.items() if t == "tf2_msgs/msg/TFMessage"]
    if not base:
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                    rosbag2_py.ConverterOptions("", ""))
        reader.set_filter(rosbag2_py.StorageFilter(topics=[out["odom"]]))
        base = deserialize_message(reader.read_next()[1], Odometry).child_frame_id.lstrip("/")
        if not base:
            raise RuntimeError(f"{out['odom']} has no child_frame_id: pass base_frame:=...")
    out["base"] = base
    return out


def matrix(transform) -> np.ndarray:
    """4x4 matrix of a geometry_msgs Transform."""
    q = np.array([transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w])
    x, y, z, w = q / max(np.linalg.norm(q), 1e-9)
    out = np.eye(4)
    out[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    out[:3, 3] = [transform.translation.x, transform.translation.y, transform.translation.z]
    return out


def find_transform(edges: dict, target: str, source: str):
    """4x4 matrix that takes points from ``source`` to ``target``, or None if ``edges``
    {(parent, child): matrix} do not connect them."""
    seen, todo = {target: np.eye(4)}, [target]
    while todo:
        at = todo.pop()
        for (parent, child), m in edges.items():
            for a, b, step in ((parent, child, m), (child, parent, np.linalg.inv(m))):
                if a == at and b not in seen:
                    seen[b] = seen[at] @ step
                    todo.append(b)
    return seen.get(source)


def cloud_xyz(msg) -> np.ndarray:
    """(N, 3) finite points of a PointCloud2 with little-endian float32 x, y, z."""
    at = {f.name: f.offset for f in msg.fields if f.datatype == 7}
    if msg.is_bigendian or not all(c in at for c in "xyz"):
        raise RuntimeError("the point cloud has no little-endian float32 x, y, z")
    raw = np.frombuffer(bytes(msg.data), np.uint8)
    raw = raw[: len(raw) // msg.point_step * msg.point_step].reshape(-1, msg.point_step)
    xyz = np.concatenate([raw[:, at[c]: at[c] + 4] for c in "xyz"], 1).copy().view("<f4")
    return xyz[np.isfinite(xyz).all(1)].astype(np.float64)


def ground_under_robot(xyz: np.ndarray) -> tuple | None:
    """(height of the ground at x = y = 0, roughness) from a plane through the lowest
    points of the nearest square metres. None if too little ground is seen."""
    far = np.hypot(xyz[:, 0], xyz[:, 1])
    xyz = xyz[(far > 1.0) & (far < 6.0)]
    cells = np.floor(xyz[:, :2]).astype(int)
    low = []
    for cell in np.unique(cells, axis=0):
        p = xyz[(cells == cell).all(1)]
        if len(p) >= 5:
            low.append([*(cell + 0.5), np.percentile(p[:, 2], 10)])
    if len(low) < 6:
        return None
    low = np.array(sorted(low, key=lambda c: math.hypot(c[0], c[1]))[:30])
    low = low[low[:, 2] < np.percentile(low[:, 2], 30) + 0.5]       # not the walls
    a = np.c_[low[:, :2], np.ones(len(low))]
    keep = np.ones(len(low), bool)
    for _ in range(4):
        plane = np.linalg.lstsq(a[keep], low[keep, 2], rcond=None)[0]
        off = np.abs(low[:, 2] - a @ plane)
        keep = off < max(0.05, 1.5 * np.median(off))
        if keep.sum() < 6:
            return None
    return float(plane[2]), float(np.median(off))


def read_lidar_bag(path: str, lidar: str = "", odom: str = "", base: str = "", fixed: str = "") -> dict:
    """Topics, frames and ground height of a rosbag2, for lidar_forecast_node. ``odom`` in
    the result is empty if the bag's TF already tells where the robot is; ``static`` holds
    the transforms of /tf_static, {(parent, child): [x, y, z, qx, qy, qz, qw]}."""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from tf2_msgs.msg import TFMessage

    storage, topics = bag_topics(path)
    lidar = pick(topics, LIDAR_TYPES, "lidar", lidar, LIDAR_WORDS)
    try:
        odom = pick(topics, ODOM_TYPES, "odom", odom, ("odom",))
    except RuntimeError:
        if odom:
            raise
    tf = [n for n, (t, _) in topics.items() if t == "tf2_msgs/msg/TFMessage"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions("", ""))
    edges, first, pose, lidar_frame, static = {}, None, None, "", {}
    static_topics = [n for n in tf if n.endswith("tf_static")]
    tf = [n for n in tf if n not in static_topics]
    if static_topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=static_topics))
        while reader.has_next():
            for x in deserialize_message(reader.read_next()[1], TFMessage).transforms:
                key, p, q = (x.header.frame_id, x.child_frame_id), x.transform.translation, x.transform.rotation
                edges[key] = matrix(x.transform)
                static[key] = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        reader.seek(0)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in (lidar, odom, *tf) if t]))
    while reader.has_next():
        topic, raw, t = reader.read_next()
        first = t if first is None else first
        # the first seconds tell it all; look longer for what is missing
        if t - first > (5e9 if lidar_frame and (pose or not odom) else 60e9):
            break
        if topic == lidar:
            lidar_frame = lidar_frame or deserialize_message(raw, PointCloud2).header.frame_id
        elif topic in tf:
            for x in deserialize_message(raw, TFMessage).transforms:
                edges[x.header.frame_id, x.child_frame_id] = matrix(x.transform)
        elif pose is None:
            pose = deserialize_message(raw, Odometry)
    fixed = fixed or (pose.header.frame_id if pose else "") or "odom"
    base = base or (pose.child_frame_id if pose else "") or "base_link"
    frames = ", ".join(sorted({f for e in edges for f in e})) or "none"
    if find_transform(edges, fixed, base) is not None:
        odom = ""
    elif not odom:
        raise RuntimeError(f"nothing says how the robot moves: the bag has no nav_msgs/Odometry, and its TF "
                           f"does not connect '{fixed}' to '{base}'. TF frames: {frames}. Pass "
                           "fixed_frame:=... (one that does not move with the robot) and base_frame:=...")
    mount = find_transform(edges, base, lidar_frame)
    if mount is None:
        raise RuntimeError(f"the bag's TF does not say where the LiDAR '{lidar_frame}' is on the robot "
                           f"'{base}'. TF frames: {frames}. Pass base_frame:=..., or base_frame:={lidar_frame} "
                           "if the LiDAR is level")
    # Scans from all over the bag: a legged robot may lie down at the start. Trust the
    # smoothest half of the ground.
    info = rosbag2_py.Info().read_metadata(path, "")
    start, length = info.starting_time.nanoseconds, info.duration.nanoseconds
    reader.set_filter(rosbag2_py.StorageFilter(topics=[lidar]))
    found = []
    for k in range(SCANS):
        reader.seek(int(start + length * (k + 0.5) / SCANS))
        if reader.has_next():
            xyz = cloud_xyz(deserialize_message(reader.read_next()[1], PointCloud2))
            found.append(ground_under_robot(xyz @ mount[:3, :3].T + mount[:3, 3]))
    found = sorted((g for g in found if g), key=lambda g: g[1])
    ground = float(np.median([z for z, _ in found[: (len(found) + 1) // 2]])) if found else None
    return {"lidar": lidar, "odom": odom, "tf": tf, "static": static, "base": base, "fixed": fixed,
            "ground_z": ground}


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


def lidar_rviz_config(text: str, lidar: str, base: str, fixed: str) -> str:
    """rviz/lidar_forecast.rviz for another robot."""
    text = text.replace("/lidar/points", lidar)
    # bags often hold best-effort sensors, which a reliable subscriber never hears
    text = text.replace("Reliability Policy: Reliable", "Reliability Policy: Best Effort")
    text = re.sub(r"(Reference|Target) Frame: base_link", rf"\g<1> Frame: {base}", text)
    # the grid stays around the robot: the odometry may start far away, and at any height
    text = text.replace("Reference Frame: odom", f"Reference Frame: {base}")
    text = re.sub(r"(Offset:\n\s+X: )\S+", r"\g<1>0", text)
    return text.replace("Fixed Frame: odom", f"Fixed Frame: {fixed}")
