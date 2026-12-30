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

## Pretrained head

The head from the animation in the main README, for LeJEPA and nuScenes'
`CAM_FRONT`: 48×48 cells of 0.5 m (24 m ahead, ±12 m), 4 steps of 0.5 s.

**The head is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(non-commercial), not Apache-2.0**, because it is trained on
[nuScenes](https://www.nuscenes.org/terms-of-use) © Motional. Motional has not
endorsed it.

```bash
# 1.2 MB head, 44 MB encoder (Apache-2.0)
wget https://github.com/rsasaki0109/worldmodels_ros2/releases/download/occupancy-head-nuscenes-v1/occupancy_head_lejepa_nuscenes.npz
wget https://huggingface.co/jepacpp/lejepa-vits16-pretrain-in1k-GGUF/resolve/main/lejepa-vits16-pretrain-in1k-f16.gguf

colcon build --packages-up-to world_model_runtime world_model_viz --cmake-args -DWORLD_MODEL_CPP_JEPA=ON
source install/setup.bash
ros2 run world_model_runtime occupancy_node --ros-args \
    -p occupancy_head:=occupancy_head_lejepa_nuscenes.npz \
    -p model_id:=lejepa-vits16-pretrain-in1k-f16.gguf \
    -p qos_overrides./image.subscription.reliability:=reliable
```

To feed it a scene it was not trained on, get `v1.0-mini` from nuScenes (free,
needs an account), turn a scene into a bag, and play it. Run each `ros2` and
`rviz2` command in its own terminal, with the workspace sourced:

```bash
pip install rosbags pillow
PYTHONPATH=world_model_py python3 world_model_py/test/nuscenes_to_rosbag.py \
    --nuscenes-root /data/nuscenes --scene scene-0916 --out scene-0916

ros2 run image_transport republish --ros-args -p in_transport:=compressed -p out_transport:=raw \
    -r in/compressed:=/CAM_FRONT/image_raw/compressed -r out:=/image
ros2 run world_model_viz occupancy_marker_node --ros-args -p threshold:=50
rviz2 -d install/world_model_viz/share/world_model_viz/rviz/imagination.rviz   # zoom out: 24 m
ros2 bag play scene-0916 -r 0.5                                                # needs /cmd_vel, in the bag
```

`-r 0.5` lets a 4-core CPU keep up with all frames. Without the `reliable`
setting, most of these 1600×900 images were lost on the way to the node when we
tried it, whatever the CPU. `republish` needs
`ros-$ROS_DISTRO-compressed-image-transport`.

What to expect, as IoU on visible cells (the prior is one fixed map, the average
of the training scenes):

| scenes not trained on | all: head / prior | vehicles and people: head / prior |
|---|---|---|
| 11 from the recordings it was trained on | 0.39 / 0.23 | 0.14 / 0.06 |
| 9 from `v1.0-mini`: 8 from other recordings, 3 at night | 0.23 / 0.18 | 0.12 / 0.08 |

So it transfers only partly: on three of the nine mini scenes it is no better than
the prior, and at night it can fail (`scene-1100`: 0.05 vs 0.16). It often misses people and
cones. Do not use it to keep a robot or a car safe.

**On your own camera** it is untested, and the head has nuScenes' camera
position and lens built in. For a robot,
[train a head from your rosbag](../README.md#your-own-robot-train-from-a-rosbag).

## Interface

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
