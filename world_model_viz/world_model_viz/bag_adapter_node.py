"""Give occupancy_node what it needs from a recording: a small raw image and the
robot's motion.

Decodes (``Image`` or ``CompressedImage``), resizes to the width the head was
trained at, and turns odometry poses into [forward speed, yaw rate] the way the
training script does: the twist field is often empty in recordings.

    in:  image (or image/compressed), odom     out: ~/image, ~/cmd_vel
"""
from __future__ import annotations

import io
import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage, Image

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8UC1": 1, "8UC3": 3}


def to_rgb(msg):
    """(H, W, 3) uint8 from an Image, or None for an encoding this does not read."""
    n = _CHANNELS.get(msg.encoding)
    if n is None or len(msg.data) < msg.step * msg.height or msg.step < n * msg.width:
        return None
    a = np.frombuffer(msg.data, np.uint8)[: msg.step * msg.height].reshape(msg.height, msg.step)
    a = a[:, : n * msg.width].reshape(msg.height, msg.width, n)
    if n == 1:
        return np.repeat(a, 3, axis=2)
    a = a[:, :, :3]
    return a[:, :, ::-1] if msg.encoding in ("bgr8", "bgra8", "8UC3") else a


def ego_motion(old, new):
    """(forward speed, yaw rate) between two (t, x, y, yaw) poses."""
    dt = new[0] - old[0]
    dx, dy = new[1] - old[1], new[2] - old[2]
    forward = dx * math.cos(old[3]) + dy * math.sin(old[3])
    return forward / dt, math.remainder(new[3] - old[3], 2 * math.pi) / dt


class BagAdapterNode(Node):
    def __init__(self):
        super().__init__("bag_adapter")
        self._width = self.declare_parameter("image_width", 448).value
        self._window = self.declare_parameter("motion_window", 0.3).value     # s
        compressed = self.declare_parameter("compressed", True).value
        self._poses = deque()
        self._image_pub = self.create_publisher(Image, "~/image", 5)
        self._cmd_pub = self.create_publisher(Twist, "~/cmd_vel", 5)
        self.create_subscription(CompressedImage if compressed else Image, "image", self._on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self._on_odom, qos_profile_sensor_data)

    def _on_image(self, msg) -> None:
        from PIL import Image as Pil

        try:
            if isinstance(msg, CompressedImage):
                img = Pil.open(io.BytesIO(bytes(msg.data))).convert("RGB")
            else:
                rgb = to_rgb(msg)
                if rgb is None:
                    raise ValueError(f"encoding '{msg.encoding}' is not supported")
                img = Pil.fromarray(np.ascontiguousarray(rgb))
        except (OSError, ValueError) as exc:
            self.get_logger().warning(f"cannot read the image: {exc}", throttle_duration_sec=5.0)
            return
        height = int(round(img.height * self._width / img.width))
        a = np.asarray(img.resize((self._width, height), Pil.BILINEAR))
        out = Image(height=height, width=self._width, encoding="rgb8", step=3 * self._width)
        out.header = msg.header
        out.data = a.tobytes()
        self._image_pub.publish(out)

    def _on_odom(self, msg) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        poses = self._poses
        if poses and t <= poses[-1][0]:
            if t == poses[-1][0]:
                return
            poses.clear()                                     # the bag started over
        poses.append((t, p.x, p.y, yaw))
        while len(poses) > 2 and t - poses[1][0] >= self._window:
            poses.popleft()
        if len(poses) > 1 and t - poses[0][0] >= 0.5 * self._window:
            out = Twist()
            out.linear.x, out.angular.z = ego_motion(poses[0], poses[-1])
            self._cmd_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BagAdapterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():      # not just interrupted by the shutdown (Ctrl-C in a launch)
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
