# Demos

All of these run without a GPU, on the `dummy` adapter: a deterministic stand-in
for a model. Those with ROS need [everything built](install.md). The demos with a trained head and with a LiDAR are in the [main README](../README.md#1-see-a-trained-head-at-work-rviz).

## Command line, no ROS

```bash
cd world_model_py
python3 -m world_model_py.cli list
python3 -m world_model_py.cli bench --adapter dummy --out report.html
# -> report.html with latency p50/p95, throughput, VRAM

python3 -m world_model_py.cli bench-compare --adapters dummy,remote --out compare.html
# -> one dashboard comparing adapters; spins a local server to measure the
#    remote adapter's HTTP overhead (e.g. dummy ~0.6ms vs remote ~11ms p50)
```

A live version of this dashboard is published to GitHub Pages on every push:
**<https://rsasaki0109.github.io/worldmodels_ros2/>**.

## ROS 2 runtime

```bash
# in the repository, dependencies installed (install.md)
colcon build
source install/setup.bash

# launch the runtime + a synthetic observation publisher (dummy adapter)
ros2 launch world_model_bringup dummy_runtime.launch.py

# in another terminal
ros2 topic echo /world_model_runtime/future_state
ros2 topic echo /world_model_runtime/risk_score
```

## Imagination in RViz

One command brings up the dummy runtime, synthetic observations, the
imagination viewer and RViz. The predicted occupancy is stacked along +z
(higher = further into the future) and coloured green→red (near→far), with a
risk readout on top — all from the GPU-free dummy model.

```bash
ros2 launch world_model_viz imagination_demo.launch.py     # rviz:=false on headless
```

![imagined future occupancy + risk](imagination.gif)

<sub>Top-down: a robot and an obstacle whose future occupancy the model predicts
(green = soon → red = later), with the risk of the planned action. The viewer
republishes `MarkerArray` on `/world_model_viz/imagination`.</sub>

## Imagination in Foxglove

No ROS needed to *look*: a recorded clip ships in the repo. Open
[Foxglove](https://foxglove.dev/) → "Open local file" →
[`world_model_viz/demo/imagination.mcap`](../world_model_viz/demo/imagination.mcap),
then import the layout
[`world_model_viz/foxglove/imagination.json`](../world_model_viz/foxglove/imagination.json)
(menu → Layouts → Import). You get the 3D imagined-occupancy view plus a live
risk plot. To capture your own, record any run:

```bash
ros2 bag record -s mcap -o my_run \
    /world_model_viz/imagination /world_model_runtime/risk_score
```

(If the layout doesn't import cleanly on your Foxglove version, just add a **3D**
panel and enable the `/world_model_viz/imagination` topic — markers carry their
own colors.)

## Replay your own rosbag2

Feed a recorded drive through the World Model — no robot, no synthetic publisher.
The `bag_relay` node joins camera + `cmd_vel` + `odom` into
`world_model_msgs/Observation`; the launch file starts bag play, the runtime,
the imagination viewer and RViz.

```bash
ros2 launch world_model_bringup replay_imagination.launch.py \
    bag:=/path/to/my_drive \
    adapter:=dummy          # or ijepa / vjepa2 on a GPU box

# topic names differ in your bag? override them:
#   image_topic:=/front_camera/image_raw action_topic:=/control/cmd state_topic:=/localization/odom
# headless:
#   rviz:=false
```

Record your own bag first:

```bash
ros2 bag record -s mcap -o my_drive /camera/image_raw /cmd_vel /odom
```

**Record an experience memory while replaying** (for learning-free counterfactual
planning). The `experience_recorder` encodes each frame, pairs consecutive
latents with steering (`cmd_vel.angular.z`), and writes `experience.npz` when
the bag finishes. `planning_node` reloads the file automatically.

```bash
ros2 launch world_model_bringup replay_imagination.launch.py \
    bag:=/path/to/my_drive \
    record_experience:=true \
    experience_out:=/tmp/experience.npz

# after bag play ends (~3s idle), imagine L / straight / R:
ros2 service call /world_model_planning/imagine_futures \
    world_model_msgs/srv/ImagineFutures \
    "{steering_options: [-0.7, 0.0, 0.7], horizon: 12}"
```

Use `adapter:=ijepa` on a GPU box for real latent encoding; `dummy` works
GPU-free for pipeline smoke tests.

## Counterfactual replay

A synthetic driving bag ships in the repo. This replays it, records
`experience.npz`, auto-calls `ImagineFutures`, and shows the L / straight / R
mosaic in RViz — no robot, no dataset download, GPU-free with `dummy`.

```bash
ros2 launch world_model_bringup replay_counterfactual_demo.launch.py
# faster replay: rate:=3.0   headless: rviz:=false
```

Topics: `/counterfactual_viz/counterfactual/mosaic` (Image) and
`…/markers` (MarkerArray). Rebuild the bundled bag with
`python3 world_model_bringup/scripts/build_demo_bag.py`.

Open the counterfactual clip in [Foxglove](https://foxglove.dev/) with layout
[`world_model_viz/foxglove/counterfactual.json`](../world_model_viz/foxglove/counterfactual.json)
(record `/counterfactual_viz/counterfactual/mosaic` during a replay).
