# world_model_runtime

Two C++ nodes that publish `world_model_msgs/FutureOccupancy` for the Nav2 plugins:

- [`lidar_forecast_node`](#lidar_forecast_node): from a 3D LiDAR alone. No training, no
  weights, no GPU. **Start here if your robot has one.**
- [`occupancy_node`](#occupancy_node): from a camera and a trained head.

Both publish on the same topic: run one of them.

## `lidar_forecast_node`

It compares the obstacles of now with those of 0.5 s ago, and lets each one go on
as it moved: a person who walks keeps walking, a wall stays.

```bash
colcon build --packages-up-to world_model_runtime && source install/setup.bash
ros2 run world_model_runtime lidar_forecast_node --ros-args -r points:=/lidar/points
```

To see it in RViz on a bundled recording, without a robot or Gazebo:
`ros2 launch world_model_viz lidar_forecast_demo.launch.py`.

It needs TF from `odom` and `base_link` to the LiDAR, as Nav2 does.

### On your own recording

```bash
ros2 launch world_model_viz lidar_forecast_bag.launch.py bag:=my_run
```

The rosbag2 needs:

- a 3D LiDAR (`PointCloud2`);
- where the LiDAR is on the robot, in `/tf_static`;
- how the robot moves: `nav_msgs/Odometry`, or TF from a fixed frame such as `odom`.

Topics, frames and the height of the ground are found in the bag, and printed at the start.
Name one if the wrong one is picked; `ros2 launch … --show-args` lists the options. Useful
ones: `start:=60` skips the first minute; `min_range:=0.6` leaves out points that hit the
robot itself or its driver. Tried on a wheeled robot (CrowdBot) and a walking one
(GrandTour's ANYmal). Convert a ROS 1 `.bag` with `rosbags-convert` first.

### Results and limits

**How good is it?** On recordings of real places, against the same LiDAR labels as the
trained heads (IoU on visible cells, 12 m ahead, ±6 m):

| | 0.5 s | 1 s | 1.5 s | 2 s |
|---|---|---|---|---|
| CrowdBot, busy market street, 7 recordings: **forecast** | **0.48** | **0.42** | **0.37** | **0.35** |
| the current map, held | 0.39 | 0.32 | 0.31 | 0.30 |
| GrandTour, one busy street, walking ANYmal: **forecast** | **0.55** | **0.48** | **0.44** | **0.40** |
| the current map, held | 0.48 | 0.39 | 0.37 | 0.35 |

It is better at every step on all 8 recordings. In the market street, 17% of the occupied
cells 1 s ahead are more than a cell away from any forecast one, against 31% for the
held map. A scan takes 2 to 5 ms on one CPU core.

**Does it help Nav2?** In our Gazebo world, with
[`WorldModelTimeCritic`](../world_model_mppi_critics/README.md) (MPPI) and `change_rate` 0.3, episodes with a
contact fell from 14 to 3 of 15 when the pedestrians walk straight, and from 20 to 12 of 30
when they stop and turn abruptly
([details and limits](../docs/gazebo_closed_loop.md#with-the-lidar-forecast)).
[How to set it up on your robot](../docs/nav2.md#avoid-moving-people-on-your-own-robot).
Do not feed it to `WorldModelLayer` with every cell `LETHAL`: the robot often gave up.

**`change_rate`: 0.3 suits real crowds.** On 7 CrowdBot recordings, the squared error of
the probabilities (Brier score) fell by 14 to 18% on every one, compared with one certain
future. The value was chosen on the same recordings. Use it with a reader that takes
probabilities, such as `WorldModelTimeCritic` with `by_probability`; `gz_nav.launch.py
wm_mode:=critic_prob` sets both.

**What it cannot do.** People who turn, stop or start surprise it, unless you set
`change_rate`; even then it only knows that they may. It does not know what
is behind other things. Anything over 2 m across counts as standing still, so cars and
tight groups are not followed. Do not rely on it alone to keep people safe.

| | name | type |
|---|---|---|
| sub | `points` | `sensor_msgs/PointCloud2` with float32 `x`, `y`, `z` |
| sub | `/tf`, `/tf_static` | `fixed_frame` → `occupancy_frame` → the LiDAR |
| pub | `/world_model_runtime/future_occupancy` | `world_model_msgs/FutureOccupancy`: 100 = occupied, 0 = not, or not seen (with `change_rate`: probability in percent) |

| parameter | default | |
|---|---|---|
| `occupancy_frame` | `base_link` | frame of the grids |
| `fixed_frame` | `odom` | a frame that does not move with the robot |
| `rows`, `cols`, `resolution` | `48`, `48`, `0.25` | grid size (cells along y and x) and cell size (m) |
| `origin_x`, `origin_y` | `-6.0`, `-6.0` | lower corner of the grid (m): by default the robot is in the middle |
| `change_rate` | `0.0` | how often people stop, turn or set off again (per second). `0`: never, and cells are 0 or 100. Above it, cells are probabilities in percent; `0.3` leaves the cells of 50 and more as they were for 2 s |
| `horizon`, `dt` | `4`, `0.5` | steps, and seconds per step |
| `min_obstacle_height`, `max_obstacle_height` | `0.3`, `2.0` | points between these heights above the ground are obstacles (m) |
| `ground_height` | `0.0` | the ground under the robot, in `occupancy_frame` (m): negative if that frame is in the body, as on legged robots |
| `max_ground_slope` | `0.15` | steepest ground that is not an obstacle (rise over run) |
| `min_range` | `0.3` | closer points are the robot itself (m from the centre of `occupancy_frame`) |
| `max_speed` | `2.0` | fastest motion it looks for (m/s) |
| `max_size` | `2.0` | larger things stand still (m) |
| `min_period` | `0.0` | publish at most this often (s); all scans are used |

It is also a component, `world_model_runtime::LidarForecastNode`.

<sub>[CrowdBot_v2](https://doi.org/10.5281/zenodo.17719415) (CC BY 4.0) is by
Dominik Wojcikiewicz, Aude Billard and Diego Paez-Granados; see also the [original dataset](https://doi.org/10.21227/ak77-d722). We used the seven
recordings of 2021-04-24 (`rds`), front LiDAR. GrandTour is by Frey, Tuna et al.</sub>

## `occupancy_node`

Camera image in, `world_model_msgs/FutureOccupancy` out, in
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

### Pretrained head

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
needs an account), turn a scene into a bag, and play it:

```bash
# in the virtual environment of docs/install.md
PYTHONPATH=world_model_py ~/wm_venv/bin/python world_model_py/test/nuscenes_to_rosbag.py \
    --nuscenes-root /data/nuscenes --scene scene-0916 --out scene-0916

ros2 launch world_model_viz occupancy_bag.launch.py bag:=scene-0916 rate:=0.5 \
    head:=occupancy_head_lejepa_nuscenes.npz model_id:=lejepa-vits16-pretrain-in1k-f16.gguf
```

`rate:=0.5` lets a 4-core CPU keep up with all frames, if RViz has a GPU to draw
with (else lower it, or use `rviz:=false`). The `reliable` setting
above is for a node that gets full-size images: without it, most 1600×900 images
were lost on the way when we tried it, whatever the CPU. The launch file sends
small ones and does not need it.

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
[train a head from your rosbag](../docs/train_from_rosbag.md).

### Interface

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
