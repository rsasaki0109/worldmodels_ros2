# worldmodels_ros2

[![ci](https://github.com/rsasaki0109/worldmodels_ros2/actions/workflows/ci.yml/badge.svg)](https://github.com/rsasaki0109/worldmodels_ros2/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](https://docs.ros.org/en/jazzy/)
[![benchmark](https://img.shields.io/badge/benchmark-live-3b82f6.svg)](https://rsasaki0109.github.io/worldmodels_ros2/)

**Run world models — V-JEPA 2, I-JEPA, or your own — on ROS 2 and Nav2.**

![A car drives through real streets; coloured boxes mark where its camera predicts obstacles over the next 2 seconds](docs/occupancy_hero.webp)

<sub>**One camera in, the next 2 seconds of occupancy out.** A LeJEPA encoder and a
small trained head, on nuScenes scenes they were not trained on. The predictions
are drawn unsmoothed, on clips picked to look good. It misses small things such as
cones and people, so do not rely on it alone; [the numbers are
here](docs/occupancy.md#real-data-nuscenes-labels-from-lidar--boxes). The
[C++ node](world_model_runtime/README.md) serves it to Nav2: [download this
head](world_model_runtime/README.md#pretrained-head).
Images: [nuScenes](https://www.nuscenes.org/) © Motional; this video is
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not Apache-2.0.</sub>

Camera topics or a rosbag2 go in. Typed ROS 2 messages come out: future
occupancy for the Nav2 costmap and controllers, imagined futures for RViz and
Foxglove, and a surprise score for anomaly monitoring. Try it with no GPU, no
robot, no download and no Gazebo or Nav2, on Ubuntu 24.04 with
[ROS 2 Jazzy desktop](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
and `ros-dev-tools`:

```bash
source /opt/ros/jazzy/setup.bash
git clone https://github.com/rsasaki0109/worldmodels_ros2 && cd worldmodels_ros2
colcon build --packages-up-to world_model_viz && source install/setup.bash
ros2 launch world_model_viz occupancy_demo.launch.py
```

It loops a bundled 20 s Gazebo recording through the C++ node and a head trained
on other recordings of that world: [what you see](#1-see-a-trained-head-at-work-rviz).
The Nav2 parts and training need a few more packages: [install guide](docs/install.md).

## What you can do with it

| you want to | start here | state |
|---|---|---|
| see it work, without a robot | [demo in RViz](#1-see-a-trained-head-at-work-rviz) | one command, no GPU |
| train on your own recording | [train from a rosbag](#your-own-robot-train-from-a-rosbag) | works without annotation; accuracy on a real robot is still low |
| forecast moving people from a 3D LiDAR | [`lidar_forecast_node`](world_model_runtime/README.md#lidar_forecast_node) | no training, no GPU, a few ms per scan |
| put predictions into Nav2 | [Nav2](#into-nav2) | costmap layer, DWB critic and MPPI critic; tested in Gazebo |
| run a JEPA on a CPU, in C++ | [`occupancy_node`](world_model_runtime/README.md) | about 105 ms per frame with LeJEPA on 4 threads |
| get an alarm when the camera sees something unusual | [anomaly monitor](docs/anomaly_monitor.md) | I-JEPA or V-JEPA 2, best on a GPU |
| imagine "what if I steer left?" | [imagination and planning](docs/imagination.md) | tried on recorded driving video, not on a robot |
| turn a rosbag2 into a LeRobot dataset | [dataset export](docs/dataset_export.md) | no GPU |
| plug in your own or a remote model | [architecture and adapters](docs/architecture.md) | one Python class; a reference server for remote GPUs |

It is **not** a foundation model, a simulator, a safety-certified controller, or a
replacement for Nav2 or Autoware. It is the layer that lets ROS 2 call a world
model the same way every time and get typed messages back.

## Limits to know first

- **Do not steer a robot with these predictions alone.** On unseen recordings of a
  real walking robot, our best head reaches a mean IoU of 0.19. A fixed average map
  gets 0.12, and holding the true current map 0.65
  ([details](docs/train_from_rosbag.md#results-on-a-real-robot)).
- **With a 3D LiDAR on the robot, use [`lidar_forecast_node`](world_model_runtime/README.md#lidar_forecast_node)
  instead of a camera head.** Adding the camera head to the LiDAR's map gained almost
  nothing in our tests.
- **In Gazebo, the LiDAR forecast reduces contacts with pedestrians but does not end
  them.** With the MPPI critic (`critic_prob`), episodes with a contact fell from 14 to 3
  of 15 when they walk straight, and from 20 to 12 of 30 when they stop and turn abruptly.
  The camera head did not prevent contacts even with straight walkers. Nothing here was
  tested on a real robot ([details](docs/gazebo_closed_loop.md)).

## 1. See a trained head at work (RViz)

```bash
colcon build --packages-up-to world_model_viz && source install/setup.bash
ros2 launch world_model_viz occupancy_demo.launch.py       # rviz:=false on headless
```

![RViz: camera image, predicted cells and LiDAR points](docs/occupancy_demo.webp)

<sub>The camera image goes in, cells come out: green = occupied 0.5 s ahead, red =
2 s ahead (higher). White dots are the LiDAR of the same moment, for comparison
only; the model does not see them.</sub>

Look for the pedestrians: their cells lean towards where they are walking. On the
5-minute recording this clip is from, which the head was not trained on, it
reaches a mean IoU of 0.58 on visible cells (0.08 for a fixed average map). It
still misses some pedestrians, mostly close or far ones, and the solid block
behind the left wall is space the camera cannot see: ignore it. The clip was
chosen for its many crossings. This is a simulated world and a head made for it;
for a real robot, [train on your own rosbag](#your-own-robot-train-from-a-rosbag).

**With a 3D LiDAR instead of a camera**, nothing needs training:

```bash
ros2 launch world_model_viz lidar_forecast_demo.launch.py
```

![RViz: LiDAR points and predicted cells around the robot](docs/lidar_forecast_demo.webp)

<sub>Same colours; the fainter a cell, the less likely. White is the LiDAR, here the
input. The simulated pedestrians stop, turn and change speed at random, so some
predictions are wrong. [How it works and how good it is](world_model_runtime/README.md#lidar_forecast_node).</sub>

The same on your own rosbag2 (details and options:
[LiDAR forecast on a recording](world_model_runtime/README.md#on-your-own-recording)):

```bash
ros2 launch world_model_viz lidar_forecast_bag.launch.py bag:=my_run
```

More demos, all without a GPU: [command line, ROS 2 runtime, Foxglove, replaying your
own rosbag2](docs/demos.md).

## Your own robot: train from a rosbag

You need a recording with a camera (and its `CameraInfo`), a LiDAR `PointCloud2`,
`nav_msgs/Odometry` and the sensor mounts in `/tf_static`. ROS 1 `.bag` and rosbag2
both work for training. No annotation is needed: the LiDAR shows what was really
there 0.5 to 2 s later.

Record at least 2 minutes in total; hours are better. With 4 or more recordings,
whole recordings are held out to measure the accuracy. With fewer, parts of the same
recordings are, so the printed score looks better than it will be in a new place.

```bash
# 1. train; needs PyTorch, runs on a CPU with the pixels encoder
sudo apt install python3-venv
python3 -m venv ~/wm_venv && ~/wm_venv/bin/pip install rosbags pillow torch
~/wm_venv/bin/python world_model_py/test/train_occupancy_head.py --data rosbag \
    --bags my_run1 my_run2 --grid-cells 48 --grid-res 0.25 --encoder pixels --out occ_out

# 2. look at the result in RViz, on a rosbag2 it was not trained on
ros2 launch world_model_viz occupancy_bag.launch.py \
    bag:=my_run3 head:=occ_out/occupancy_head_pixels.npz
```

Topics, frames and rates are found in the bag, and each can be overridden. Record
where the robot will work.
[Full guide, other encoders and real-robot results](docs/train_from_rosbag.md).

No recording at hand? [Download a head trained on
nuScenes](world_model_runtime/README.md#pretrained-head).

## Into Nav2

`world_model_msgs/FutureOccupancy` comes from [`occupancy_node`](world_model_runtime/README.md#occupancy_node)
(camera and a trained head) or [`lidar_forecast_node`](world_model_runtime/README.md#lidar_forecast_node)
(3D LiDAR, nothing to train). Three compiled plugins read it:

| plugin | what it does |
|---|---|
| [`world_model_costmap`](world_model_costmap/README.md) | marks predicted cells in the costmap, for any planner or controller |
| [`world_model_dwb_critics`](world_model_dwb_critics/README.md) | scores DWB trajectories against the prediction |
| [`world_model_mppi_critics`](world_model_mppi_critics/README.md) | scores MPPI trajectories, comparing each point with the prediction for that moment |

```bash
# preview in RViz, without running Nav2; build everything first (docs/install.md)
ros2 launch world_model_bringup nav2_avoidance_demo.launch.py
```

![World Model predicted occupancy steers around the lethal union](docs/nav2_avoidance.gif)

**[Set it up on your own robot](docs/nav2.md#avoid-moving-people-on-your-own-robot)** (3D LiDAR
and MPPI, nothing to train) · [Nav2 demos and checks](docs/nav2.md) · [closed-loop results in
Gazebo](docs/gazebo_closed_loop.md)

## Packages

| package | type | what |
|---|---|---|
| `world_model_msgs` | ament_cmake | the message/action **contract**: `Observation`, `ActionCondition`, `FutureState`, `FutureOccupancy`, `LatentState`, `RiskScore`, `Rollout`, `PredictFuture.action` |
| `world_model_py` | ament_python | adapter SDK (`load_model`), `dummy` / `ijepa` / `remote` adapters, lifecycle runtime node, `bag_relay` (rosbag2 → Observation), reference `world-model-server`, benchmark, `world-model` CLI |
| `world_model_viz` | ament_python | imagination viewer (`FutureOccupancy` + `RiskScore` → RViz); counterfactual mosaic viewer (`ImagineFutures` → Image + MarkerArray) |
| `world_model_datasets` | ament_python | `export_lerobot`: rosbag2 → LeRobot-compatible dataset (parquet + mp4 + meta), GPU-free |
| `world_model_nav2` | ament_python | score Nav2 candidate trajectories by model-based risk (`ScoreTrajectories` service + risk-coloured path markers) |
| `world_model_costmap` | ament_cmake (C++) | **compiled** `nav2_costmap_2d::Layer` that stamps predicted `FutureOccupancy` into the costmap |
| `world_model_dwb_critics` | ament_cmake (C++) | **compiled** `dwb_core::TrajectoryCritic` that scores DWB rollouts against predicted occupancy |
| `world_model_mppi_critics` | ament_cmake (C++) | **compiled** MPPI critic that scores trajectories against predicted occupancy *in time* (the point at t vs the prediction for t) |
| `world_model_cpp` | cmake (C++) | camera → future occupancy inference without Python or PyTorch (`pixels` or LeJEPA encoder + occupancy head); same `.npz` heads, 3–4× faster than numpy. ROS-free library ([README](world_model_cpp/README.md)) |
| `world_model_runtime` | ament_cmake (C++) | `occupancy_node`: camera image → `FutureOccupancy` on `world_model_cpp`; drop-in for `bag_relay` + `runtime_node` with `pixels` or LeJEPA heads. `lidar_forecast_node`: the same output from LiDAR alone ([README](world_model_runtime/README.md)) |
| `world_model_bringup` | ament_cmake | launch files + demo config |

## Documentation

- [Install](docs/install.md)
- [Demos](docs/demos.md)
- [Train from your own rosbag](docs/train_from_rosbag.md)
- [Future occupancy: how the head works, nuScenes results](docs/occupancy.md)
- [Nav2 integration](docs/nav2.md) and [closed loop in Gazebo](docs/gazebo_closed_loop.md)
- [Imagination, planning, driving inside the model, generative decoder](docs/imagination.md)
- [Anomaly monitor](docs/anomaly_monitor.md)
- [rosbag2 → LeRobot dataset](docs/dataset_export.md)
- [Architecture, interfaces, adapter SDK, remote models](docs/architecture.md)
- C++: [`world_model_cpp`](world_model_cpp/README.md) and [`world_model_runtime`](world_model_runtime/README.md)
- [Live latency benchmark](https://rsasaki0109.github.io/worldmodels_ros2/) · [Changelog](CHANGELOG.md)

## Contributing

Contributions are welcome — especially new **adapters** (model backends) and
**consumers** (Nav2 / Autoware / VLA / viz). See [CONTRIBUTING.md](CONTRIBUTING.md)
for the build/test flow and the design rules that keep adapters ROS-free and
GPU-optional.

Adapters can even live in a **separate pip package** and register via an entry
point — see the runnable
[example adapter](examples/world_model_adapter_example/) (`pip install -e .` →
`world-model list` shows it, no edits to this repo).

## License

Apache-2.0. See [LICENSE](LICENSE). Exception: `docs/occupancy_hero.webp` contains
[nuScenes](https://www.nuscenes.org/) images and is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial).
