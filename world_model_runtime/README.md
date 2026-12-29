# world_model_runtime

`occupancy_node`: camera image in, `world_model_msgs/FutureOccupancy` out, in
C++ ([`world_model_cpp`](../world_model_cpp/README.md)). No Python or PyTorch at
run time. It replaces `bag_relay` + `runtime_node` of `world_model_py` for heads
trained on the `pixels` encoder or on a JEPA in jepa.cpp's format, on the same output topic, so the costmap layer
and the critics need no change.

```bash
ros2 run world_model_runtime occupancy_node --ros-args \
    -p occupancy_head:=occupancy_head_pixels.npz -p min_period:=0.2 \
    -r image:=/camera/image_raw
```

For a JEPA, build with `--cmake-args -DWORLD_MODEL_CPP_JEPA=ON` and pass the
weights the head was trained on
([how to get them and train](../world_model_cpp/README.md#jepa-encoders)):
`-p model_id:=lejepa-vits16-pretrain-in1k-f16.gguf`.

It is also a component, `world_model_runtime::OccupancyNode`.

| | name | type |
|---|---|---|
| sub | `image` | `sensor_msgs/Image`: `rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8` |
| sub | `cmd_vel` | `geometry_msgs/Twist`: the head's ego input (zero until the first message) |
| pub | `/world_model_runtime/future_occupancy` | `world_model_msgs/FutureOccupancy` |

| parameter | default | |
|---|---|---|
| `occupancy_head` | required | trained head, `.npz` |
| `model_id` | `pixels` | `pixels` (64×64), `pixels-N`, or the path of a `.gguf` file: the encoder the head was trained on |
| `encoder_threads` | `4` | CPU threads for a `.gguf` encoder; `0` uses all cores |
| `min_period` | `0.0` | drop frames closer than this (s, by stamp). Set it to the frame spacing the head was trained at |
| `occupancy_frame` | `base_link` | frame of the grids: the base frame the head was trained in |
| `horizon` | `0` | steps to publish; `0` publishes all the head predicts |

Differences from the Python nodes:

- It publishes occupancy only, no latents or surprise score. For those, or for
  encoders that need PyTorch (`ijepa`, `vjepa2`), use `runtime_node`.
- When stamps go backwards (a bag or simulation restarted), it forgets the
  earlier frames.
- It is a plain node, not a lifecycle node.
- The image subscription is best effort by default, which also receives reliable
  publishers. Change it with the `qos_overrides./image.subscription.reliability`
  parameter (use the remapped topic name).
