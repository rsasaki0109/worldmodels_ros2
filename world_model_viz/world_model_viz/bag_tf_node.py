"""The transforms of a recording that ``ros2 bag play`` may not bring.

- fixed ones (parameters ``parents``, ``children``, and ``poses``: x y z qx qy qz qw for
  each). A bag has them once, at its start, so they are lost if it is played from later on;
- odometry (``odom``, nav_msgs/Odometry) as TF, for bags without the odom -> robot one.
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def transform(parent: str, child: str, pose) -> TransformStamped:
    out = TransformStamped()
    out.header.frame_id, out.child_frame_id = parent, child
    t, q = out.transform.translation, out.transform.rotation
    t.x, t.y, t.z, q.x, q.y, q.z, q.w = (float(v) for v in pose)
    return out


class BagTfNode(Node):
    def __init__(self):
        super().__init__("bag_tf")
        parents = self.declare_parameter("parents", [""]).value
        children = self.declare_parameter("children", [""]).value
        poses = self.declare_parameter("poses", [0.0]).value
        # empty: the frames of the odometry messages
        self._parent = self.declare_parameter("fixed_frame", "").value
        self._child = self.declare_parameter("base_frame", "").value
        self._static = StaticTransformBroadcaster(self)
        self._static.sendTransform([transform(p, c, poses[7 * k: 7 * k + 7])
                                    for k, (p, c) in enumerate(zip(parents, children)) if c])
        self._tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "odom", self._on_odom, qos_profile_sensor_data)

    def _on_odom(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        out = transform(self._parent or msg.header.frame_id, self._child or msg.child_frame_id,
                        (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        out.header.stamp = msg.header.stamp
        self._tf.sendTransform(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BagTfNode()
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
