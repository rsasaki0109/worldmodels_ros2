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
here](#real-data-nuscenes-labels-from-lidar--boxes). The
[C++ node](world_model_runtime/README.md) serves it to Nav2: [download this
head](world_model_runtime/README.md#pretrained-head).
Images: [nuScenes](https://www.nuscenes.org/) © Motional; this video is
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not Apache-2.0.</sub>

Camera topics or a rosbag2 go in. Typed ROS 2 messages come out: future
occupancy for the Nav2 costmap and controllers, imagined futures for RViz and
Foxglove, and a surprise score for anomaly monitoring. Try it with no GPU, no
robot, no download and no Gazebo or Nav2 (ROS 2 Jazzy with RViz):

```bash
colcon build --packages-up-to world_model_viz && source install/setup.bash
ros2 launch world_model_viz occupancy_demo.launch.py
```

It loops a bundled 20 s Gazebo recording through the C++ node and a head trained
on other recordings of that world: [what you see](#1-see-a-trained-head-at-work-rviz).

## Highlights

- **JEPA on ROS 2** — I-JEPA (image) and V-JEPA 2 (video) run behind one
  adapter contract, both GPU-verified; swap them by name (`adapter:=vjepa2`).
- **Into Nav2** — predicted occupancy feeds a compiled costmap layer, a DWB
  critic and an MPPI critic. Evaluated
  [closed-loop in Gazebo](#closed-loop-in-gazebo-does-it-help-nav2), including
  what it does not improve yet.
- **Train on your own rosbag** — camera + LiDAR recordings become an occupancy
  head, [with no annotation](#your-own-robot-train-from-a-rosbag).
- **C++ runtime** — one [`occupancy_node`](world_model_runtime/README.md) takes
  camera images to Nav2-ready occupancy without Python or PyTorch, with the
  `pixels` encoder or a JEPA (LeJEPA through [jepa.cpp](https://github.com/aselimc/jepa.cpp)).
- **Local ⟷ remote split** — host heavy models (Cosmos/DreamZero class) on a GPU
  box over a shared JSON wire; ROS 2 clients are unchanged. The bundled server is
  a reference host, so you bring the heavy model's adapter.
- **rosbag2 → LeRobot** dataset export, **GPU-free** (optional `lerobot` loader
  validation test included).
- **Counterfactual imagination & planning (learning-free)** — imagine *"what if I
  steer left / straight / right"* and plan to an image goal from an episodic
  retrieval world model, **no dynamics training**; validated on real public data.
- **Drive *inside* the world model** — a learned action-conditioned latent
  dynamics head (PCA + tiny MLP) you can *steer through* in real time; trained on
  a GPU but **inference is pure numpy**, so playing back needs no torch.
- **Generative decoder** — an optional learned `latent → pixel` decoder
  *synthesises* the imagined frame (incl. states never observed) instead of
  retrieving the nearest real one (PSNR ≈ 31 dB on public L2D).
- **RViz + Foxglove** imagination viewer (a playable MCAP clip is bundled).
- **Live benchmark dashboard**, republished on every push →
  <https://rsasaki0109.github.io/worldmodels_ros2/>.
- **GPU-free CI** — adapters are pure numpy, tested with no ROS and no GPU.

`worldmodels_ros2` is **not** another foundation model. It is the
[Nav2](https://github.com/ros-navigation/navigation2)/`transformers`-style
**boundary** that lets a ROS 2 developer call a World Model the same way every
time — locally for light models, remotely for heavy ones — and get back typed
futures, occupancy, latents and risk.

```
ROS 2 observation  (camera / lidar / map / ego_state / instruction / action)
        │
        ▼
worldmodels_ros2 runtime
   local adapter:  dummy, V-JEPA2, small predictor
   remote adapter: Cosmos, DreamZero, custom server
        │
        ▼
outputs:  future frames · future occupancy · latent state
          action-conditioned rollout · risk / surprise score
        │
        ▼
consumers: RViz/Foxglove · Nav2 plugin · Autoware evaluator · VLA Zoo · Walking Zoo
```

## What this is / isn't

**It is:**
- Run local **and** remote World Model adapters from ROS 2
- Predict future states from sensor streams and candidate actions
- Score trajectories and commands with model-based risk
- Visualize imagined futures in RViz/Foxglove
- Benchmark latency, VRAM and temporal consistency
- Convert rosbag2 data into robot-learning / world-model datasets

**It is not:** a foundation model · a Dreamer reimplementation · a simulator
replacement · a safety-certified controller · a replacement for Nav2 or Autoware.

## Try it in 5 minutes — no robot, no dataset, no training

Everything here runs **GPU-free**. Step 1 uses a trained head; the other steps
use the `dummy` adapter, a deterministic stand-in for a model.

### 1. See a trained head at work (RViz)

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

### 2. Standalone CLI (no ROS needed)

```bash
cd world_model_py
python -m world_model_py.cli list
python -m world_model_py.cli bench --adapter dummy --out report.html
# -> report.html with latency p50/p95, throughput, VRAM

python -m world_model_py.cli bench-compare --adapters dummy,remote --out compare.html
# -> one dashboard comparing adapters; spins a local server to measure the
#    remote adapter's HTTP overhead (e.g. dummy ~0.6ms vs remote ~11ms p50)
```

A live version of this dashboard is published to GitHub Pages on every push:
**<https://rsasaki0109.github.io/worldmodels_ros2/>**.

### 3. ROS 2 runtime

```bash
# build
colcon build
source install/setup.bash

# launch the runtime + a synthetic observation publisher (dummy adapter)
ros2 launch world_model_bringup dummy_runtime.launch.py

# in another terminal
ros2 topic echo /world_model_runtime/future_state
ros2 topic echo /world_model_runtime/risk_score
```

### 4. See the imagination (RViz)

One command brings up the dummy runtime, synthetic observations, the
imagination viewer and RViz. The predicted occupancy is stacked along +z
(higher = further into the future) and coloured green→red (near→far), with a
risk readout on top — all from the GPU-free dummy model.

```bash
ros2 launch world_model_viz imagination_demo.launch.py     # rviz:=false on headless
```

![imagined future occupancy + risk](docs/imagination.gif)

<sub>Top-down: a robot and an obstacle whose future occupancy the model predicts
(green = soon → red = later), with the risk of the planned action. The viewer
republishes `MarkerArray` on `/world_model_viz/imagination`.</sub>

### 5. See the imagination (Foxglove)

No ROS needed to *look*: a recorded clip ships in the repo. Open
[Foxglove](https://foxglove.dev/) → "Open local file" →
[`world_model_viz/demo/imagination.mcap`](world_model_viz/demo/imagination.mcap),
then import the layout
[`world_model_viz/foxglove/imagination.json`](world_model_viz/foxglove/imagination.json)
(menu → Layouts → Import). You get the 3D imagined-occupancy view plus a live
risk plot. To capture your own, record any run:

```bash
ros2 bag record -s mcap -o my_run \
    /world_model_viz/imagination /world_model_runtime/risk_score
```

(If the layout doesn't import cleanly on your Foxglove version, just add a **3D**
panel and enable the `/world_model_viz/imagination` topic — markers carry their
own colors.)

### 6. Replay your own rosbag2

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

### 7. Counterfactual replay demo (bundled bag, one command)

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
[`world_model_viz/foxglove/counterfactual.json`](world_model_viz/foxglove/counterfactual.json)
(record `/counterfactual_viz/counterfactual/mosaic` during a replay).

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
| `world_model_runtime` | ament_cmake (C++) | `occupancy_node`: camera image → `FutureOccupancy` on `world_model_cpp`; drop-in for `bag_relay` + `runtime_node` with `pixels` or LeJEPA heads ([README](world_model_runtime/README.md)) |
| `world_model_bringup` | ament_cmake | launch files + demo config |

## Architecture

```
 INPUTS  (your robot · rosbag2 · Gazebo)
   camera · lidar · map · ego_state · instruction · action_history
        │
        │  world_model_msgs/Observation         ◀── the typed contract
        ▼
 ┌────────────────────────────────────────────────────────────────────┐
 │ world_model_py — runtime + adapter SDK                              │
 │   load_model(name) → WorldModelAdapter   (numpy in · numpy out)     │
 │                                                                     │
 │   local  ── dummy   (deterministic, GPU-free)                       │
 │          └─ ijepa   (I-JEPA: image → latent → surprise)             │
 │                                                                     │
 │   remote ── RemoteAdapter ══ HTTP/JSON (wire.py) ══▶ world-model-   │
 │                                                      server         │
 │                                          swap dummy → Cosmos /      │
 │                                          DreamZero on a GPU box     │
 │                                                                     │
 │   lifecycle runtime_node  ·  world-model CLI  ·  bench (HTML)       │
 └────────────────────────────────────────────────────────────────────┘
        │
        │  FutureState · FutureOccupancy · RiskScore · LatentState · Rollout
        ▼
 OUTPUTS ─┬────────────────┬───────────────────┬───────────────────────┐
          ▼                ▼                   ▼                       ▼
  world_model_viz    world_model_nav2    world_model_datasets    your consumers
  RViz imagination   ScoreTrajectories   rosbag2 → LeRobot       VLA Zoo ·
  MarkerArray        → safest path       parquet + mp4 + meta    Walking Zoo ·
  (green→red)        (risk-coloured)     (GPU-free)              Autoware eval
```

Two rules hold the design together: **adapters are pure numpy/dataclasses** (no
ROS, no GPU to test), and the **wire format is shared** by the remote adapter and
the server (they cannot drift). Everything light runs with no GPU; only the
`ijepa` adapter and a remote Cosmos/DreamZero host need one.

### Interfaces

| kind | name | type |
|---|---|---|
| topic (sub) | `/world_model_runtime/observation` | `world_model_msgs/Observation` |
| topic (pub) | `/world_model_runtime/future_state` | `world_model_msgs/FutureState` |
| topic (pub) | `/world_model_runtime/future_occupancy` | `world_model_msgs/FutureOccupancy` |
| topic (pub) | `/world_model_runtime/risk_score` | `world_model_msgs/RiskScore` |
| topic (pub) | `/world_model_viz/imagination` | `visualization_msgs/MarkerArray` |
| topic (pub) | `/world_model_monitor/surprise`, `…/anomaly_threshold` | `std_msgs/Float32` |
| topic (pub) | `/world_model_monitor/anomaly` | `std_msgs/Bool` |
| service | `/world_model_trajectory_scorer/score_trajectories` | `world_model_msgs/srv/ScoreTrajectories` |
| topic (pub) | `/world_model_trajectory_scorer/scored_paths` | `visualization_msgs/MarkerArray` |
| HTTP | `POST /predict_future`, `GET /health` | `world-model-server` (JSON) |
| CLI | `world-model list\|info\|bench`, `export_lerobot` | — |

## Adapter SDK

Adapters operate on plain numpy/dataclasses — **no ROS, no GPU required to
test** — so backends are unit-testable and benchmarkable in isolation. The ROS
layer is the only place that touches `world_model_msgs`.

```python
from world_model_py import load_model
from world_model_py.adapters import Observation, ActionCondition
import numpy as np

wm = load_model("dummy")                       # or "remote", url=...
obs = Observation(ego_state=np.zeros(4, np.float32))
future = wm.predict_future(obs, horizon=8)     # -> FuturePrediction
risk = wm.score_trajectory(obs, ActionCondition(action=np.zeros((8, 2), np.float32)))
```

Adding a backend = subclass `WorldModelAdapter`, implement `predict_future`,
and `register("mymodel", MyAdapter)`.

### Real model: JEPA latent server (`ijepa`)

![image vs video World Model surprise on the same stream](docs/jepa_compare.gif)

<sub>Same camera stream, two real World Models on a GPU, one contract: I-JEPA
(per-frame image) and V-JEPA 2 (rolling video clip). Surprise stays low under
smooth motion and spikes on scene changes — actual model output, not a mock.</sub>

The first real backend turns a camera stream into latents and a **surprise**
score (cosine distance between successive latents — a model-based novelty /
anomaly signal). Two JEPA encoders ship:

- **`ijepa`** — I-JEPA image encoder via `transformers` (per-frame latent).
- **`vjepa2`** — **V-JEPA 2** video encoder via `torch.hub`
  (`facebookresearch/vjepa2`): buffers a rolling clip of frames and encodes the
  clip, so surprise reflects *temporal* novelty. Verified on a 16 GB GPU
  (ViT-L, fp16, clip_len 16): surprise spikes on scene cuts.

```python
load_model("ijepa",  model_id="facebook/ijepa_vith14_1k", device="cuda")
load_model("vjepa2", entry="vjepa2_vit_large", device="cuda")  # downloads weights
```

```bash
# optional extras, not required for dummy/remote or CI:
pip install "torch" "transformers>=4.40"

ros2 launch world_model_bringup dummy_runtime.launch.py \
    adapter:=ijepa model_id:=facebook/ijepa_vith14_1k
ros2 topic echo /world_model_runtime/risk_score    # surprise per frame
```

Verified on a 16 GB GPU (GPU): I-JEPA ViT-H/14, fp16, 1280-d
latents — identical frames ≈ 0 surprise, a changed frame ≈ 0.65. torch and
transformers are **optional**: imported lazily, so `dummy`/`remote` and CI need
neither.

## rosbag2 → robot-learning dataset

Turn a recording into a LeRobot-compatible dataset — **no GPU**. The image
topic is the master clock; state/action are nearest-neighbour joined to each
frame (header stamp when present) and matches outside `--tol-ms` are dropped.

```bash
ros2 run world_model_datasets export_lerobot \
    --bag ./my_bag \
    --image-topic /camera/image_raw \
    --state-topic /odom \
    --action-topic /cmd_vel \
    --fps 10 --task "drive forward" --out ./hf_dataset
```

Output (v2.1 layout): `meta/{info,episodes,tasks,stats}.json[l]`,
`data/chunk-000/episode_*.parquet`, `videos/chunk-000/<key>/episode_*.mp4`.
Supported state/action types: `nav_msgs/Odometry`, `sensor_msgs/JointState`,
`geometry_msgs/Twist[Stamped]`, `std_msgs/Float{32,64}MultiArray`.

**Loader validation (optional).** With `pip install lerobot`, convert v2.1 → v3.0
and open the dataset:

```bash
pip install lerobot
cd world_model_datasets
python3 -m pytest test/validate_lerobot_loader.py -q
```

The test exports a toy dataset, runs `lerobot.scripts.convert_dataset_v21_to_v30`,
and loads it with `LeRobotDataset`. Structural checks (parquet round-trip, ffprobe-
readable mp4, counts) run in CI without `lerobot`.

**Validated on real public data.** `test/validate_real_lerobot.py` builds a
rosbag2 from a public **LeRobot SO-101** episode (real camera video + real 6-DoF
joint state/action), converts it, and confirms the round-trip: 24/24 frames
kept, `state`/`action` shapes `[6]`, and the real joint values preserved
(`MATCH`). So the converter works on genuine robot data, not just synthetic bags.

## Remote adapters (Cosmos / DreamZero)

Heavy World Foundation Models don't fit on a 16 GB GPU, so they run on another
machine behind a JSON/HTTP boundary. The `remote` adapter is the local stub;
`world-model-server` is a reference host. Both share one wire format
(`world_model_py.wire`) so they can't drift. On a GPU box you swap the server's
backing adapter from `dummy` to a heavy one — ROS 2 clients are unchanged.

```bash
# host (GPU box in production; dummy here -> no GPU needed)
world-model-server --adapter dummy --port 8080

# ROS 2 client talks to it
ros2 launch world_model_bringup remote_runtime.launch.py
# or directly:
ros2 run world_model_py runtime_node --ros-args \
    -p adapter:=remote -p remote_url:=http://HOST:8080/predict_future
```

Endpoints: `POST /predict_future` (FuturePrediction JSON), `GET /health`. The
local↔remote round-trip is tested over real HTTP with stdlib only — the
`remote` adapter reproduces the host's output exactly.

## Counterfactual imagination & planning (learning-free)

![counterfactual driving imagination on real public data](docs/counterfactual.gif)

<sub>**"What if I steer left / straight / right?"** From a single current frame, an
episodic World Model imagines a *different future for each action* — on real
public **L2D** driving video, with **zero dynamics training**. A frozen I-JEPA
encoder + an action-conditioned **retrieval dynamics** (k-NN over real
`(latent, steering) → next_latent` transitions) is rolled out under each
counterfactual steering; imagined latents are decoded to real frames by nearest
neighbour. The branches genuinely diverge by action (L–R latent distance 0.65).</sub>

The encoder gives latents; `world_model_py.planning` adds the two pieces that
turn that into goal-reaching behaviour **without training a dynamics model**:

- **`RetrievalDynamics`** — non-parametric latent dynamics from a memory of real
  `(latent, action, next_latent)` transitions (k-NN regression). The retrieval
  analogue of DINO-WM / PLDM; runs on a CPU.
- **`plan_to_goal`** — CEM / random-shooting planner that rolls action sequences
  through the dynamics to reach a **goal latent** (visual foresight to an image goal).
- **`decode_trajectory`** — nearest-neighbour decode of imagined latents back to
  real frames (JEPA has no pixel decoder), making the imagination watchable.

Pure numpy, ROS-free and torch-free; unit-tested on CI with a toy linear system.

**Validated on real public data** (reproducible scripts, GPU optional):

| script | claim under test | result |
|---|---|---|
| `test/validate_real_counterfactual.py` | the action changes the imagined future | L/S/R branches diverge, **L–R 0.65** |
| `test/validate_real_planning.py` | plan reaches an image goal (LeRobot SO-101) | reconstructs the real trajectory, **corr 0.97**, beats no-op/random |
| `test/validate_real_foresight.py` | roll the road ahead from one frame (L2D) | trajectory traced, idx-vs-time **corr 1.00** |

**Plan to an image goal from ROS 2** — the same planner behind a service, so a
Nav2-style consumer can ask the World Model to reach a goal image:

```bash
# build an experience.npz (latents, actions, next_latents) from any rosbag /
# dataset — the validate_real_* scripts show how — then:
ros2 run world_model_py planning_node --ros-args \
    -p adapter:=ijepa -p memory_path:=experience.npz
# call it: current + goal image -> a planned action sequence
ros2 service call /world_model_planning/plan_to_goal \
    world_model_msgs/srv/PlanToGoal "{...}"
#   -> planned_action (ActionCondition) · final_cost · start_cost · success

# counterfactual: imagine one future per steering option (the hero demo, as a service)
ros2 service call /world_model_planning/imagine_futures \
    world_model_msgs/srv/ImagineFutures "{steering_options: [-0.7, 0.0, 0.7], horizon: 12}"
#   -> branches[] (imagined FutureState per option) · divergence[] · success
```

The node (`world_model_py/planning_node.py`) is a thin ROS wrapper; the planner
stays ROS-free. Both services are covered by in-process tests.

Honest scope: retrieval decodes imagined latents to *real remembered frames* (no
pixel synthesis), so this shows **action-conditioned imagination from experience**,
not pixel-accurate generation. Grounded in latent-planning world-model research:
[DINO-WM](https://arxiv.org/abs/2411.04983),
[V-JEPA 2-AC](https://arxiv.org/abs/2506.09985),
[PLDM](https://arxiv.org/abs/2502.14819),
[Navigation World Models](https://arxiv.org/abs/2412.03572).

## Drive inside the world model (learned dynamics)

![driving inside the world model: steer left / straight / right through a learned latent dynamics on real public data](docs/drive.gif)

<sub>**Steer through the model.** The retrieval dynamics above is perfect for a
one-shot *what-if* but it is not a smooth simulator — a constant action collapses
onto a remembered fixed point, so you can't keep *driving*. A small **learned**
action-conditioned latent dynamics head (PCA → tiny MLP, trained on the same real
**L2D** transitions) fixes that: a constant action keeps moving, and steering
genuinely bends the imagined route. Trained on a GPU, but the saved world is
**pure numpy** — playing it back (and the planner, and the ROS node) needs no
torch.</sub>

`world_model_py.dynamics.MLPDynamics` is a drop-in for the same `step()` interface
the planner and counterfactual demo already use — the rest of the stack is
unchanged (the planner was always dynamics-agnostic). Why a *learned* head earns
its keep over learning-free retrieval, measured on the same memory:

| dynamics | one-step latent error (cos, ↓) | constant action | steering response (L–R, ↑) | playable? |
|---|---|---|---|---|
| `RetrievalDynamics` (learning-free) | 0.010 | collapses to a fixed point | 0.68 (via episode jumps) | no — not smooth |
| `LinearDynamics` (ridge, numpy) | **0.008** | keeps moving | 0.02 (ignores steering) | no — no control |
| **`MLPDynamics`** (PCA + MLP) | 0.010 | keeps moving | **0.43** | **yes** |

So the learned MLP head is the only one that *both* keeps moving under a held
action *and* responds to steering — i.e. the only one you can actually drive. A
constant-action retrieval rollout can't move (no real forward dynamics), and a
linear head moves but can't see steering (its effect on the latent is nonlinear).

```bash
# build a playable world from real public driving video (downloads L2D, encodes
# with I-JEPA, trains the head on a GPU, writes a self-contained docs/drive_world.npz):
WM_DEVICE=cuda python3 world_model_py/test/build_drive_world.py

# drive it with the keyboard (left/right steer, up = straight, q = quit) ...
python3 world_model_py/test/play_drive.py
# ... or record a scripted session to docs/drive.gif (no display needed):
python3 world_model_py/test/play_drive.py --record "S,S,L,L,L,S,R,R,R,S"
```

`LinearDynamics` (closed-form) and the numpy inference path are unit-tested on
GPU-free CI; the torch trainer is exercised end-to-end on a toy rotation world.

Honest scope: by default, imagined latents are decoded to *real remembered
frames* (nearest neighbour — JEPA has no pixel decoder), so this is
action-conditioned imagination over a learned latent dynamics. To actually
*generate* the frames instead of retrieving them, attach the learned decoder
([below](#generative-decoder-generate-the-future-dont-retrieve-it)).

## Generative decoder (generate the future, don't retrieve it)

![retrieved vs generated: the same imagined drive, decoded by nearest-neighbour retrieval and by a learned latent->pixel decoder](docs/generated_drive.gif)

<sub>**Left: retrieved. Right: generated.** Nearest-neighbour decode can only ever
show frames that *happened*; a small learned **latent → pixel** decoder (conv net,
trained on the experience frames) *synthesises* the frame for an imagined latent —
including latents that fall *between* remembered states. Same learned-dynamics
ride, rendered both ways.</sub>

![real vs decoded reconstructions, and a latent interpolation generating frames that were never observed](docs/decoder.png)

<sub>Top: real vs decoded (reconstruction **PSNR ≈ 31 dB** on the public L2D
frames). Bottom: a straight-line interpolation in latent space — the decoder
generates plausible in-between frames that are in **no** memory.</sub>

`world_model_py.decoder.LatentDecoder` trains on `(latent, frame)` pairs and
plugs into `DriveSim` (or any imagined trajectory) so `frame()` *generates*
instead of retrieves. Unlike the numpy dynamics head, the decoder is a conv net,
so it needs torch — it is an **optional** component (lazy-imported, like the JEPA
adapters); retrieval decode stays the torch-free default.

```bash
# train the decoder on a built world and render the comparison above:
WM_DEVICE=cuda python3 world_model_py/test/validate_generative_decode.py
#   -> docs/drive_decoder.pt (the decoder), docs/decoder.png, docs/generated_drive.gif

# then drive with generated frames instead of retrieved ones:
python3 world_model_py/test/play_drive.py --generative
```

Honest scope: reconstruction quality is bounded by the small public dataset
(~750 frames), so generated frames are softer than the real ones and latent
interpolations blur — this is reconstruction-grade neural rendering, a step
toward but not yet [DIAMOND](https://arxiv.org/abs/2405.12399) /
[Oasis](https://oasis-model.github.io/)-quality generation. The same interface
takes a stronger decoder or a V-JEPA 2-AC head when you have more data.

## Runtime anomaly / OOD monitor

![runtime anomaly monitor flagging an unexpected event on real robot footage](docs/hero.gif)

<sub>Real **LeRobot SO-101** robot-camera footage → real **V-JEPA 2** latent
surprise → a self-calibrating threshold (`mean + k·σ`) that flags an unexpected
event — here the camera is briefly occluded. Calibrates on nominal operation,
**no failure data needed**.</sub>

A practical use of a World Model on a live robot: turn its **latent prediction
error** (the `ijepa`/`vjepa2` surprise) into a **runtime safety monitor**. It
self-calibrates on nominal operation (`mean + k·σ`) and raises a flag the moment
the input leaves the band — an unexpected object, an occluded camera, an
out-of-distribution scene — **without needing any failure data**.

```bash
ros2 run world_model_py monitor_node --ros-args -p adapter:=ijepa
#   ~/surprise (Float32) · ~/anomaly_threshold (Float32) · ~/anomaly (Bool)

# one-command demo: a synthetic camera with periodic occlusion events + monitor
ros2 launch world_model_bringup monitor_demo.launch.py adapter:=ijepa
ros2 topic echo /world_model_monitor/anomaly
```

**Validated on real public data** (`test/validate_real_surprise.py`, real
LeRobot SO-101 footage, scene change measured over each encoder's window —
1 frame for the image model, the clip for the video model):

| adapter | within-scene baseline | scene-change peak | separation |
|---|---|---|---|
| `ijepa` (image, per-frame) | mean 0.012 (max 0.087) | 0.14–0.21 | **12×**, fully separable |
| `vjepa2` (video, 8-frame clip) | mean 0.007 (max 0.014) | ~0.07 | **9.8×**, fully separable |

Both **fully separate** scene changes from within-scene frames (every cut
exceeds every nominal frame) — the anomaly signal is semantically grounded on
genuine robot data. The image encoder reacts in a single frame; the video
encoder's surprise rises over the clip transition (hence the windowed metric).

The detector core (`world_model_py.anomaly.AnomalyDetector`) is ROS-free and
unit-tested. This follows recent World-Model failure/OOD-monitoring work, e.g.
[anomaly detection in MBRL](https://arxiv.org/pdf/2503.02552),
[failure detection without failure data](https://arxiv.org/html/2503.08558v1),
and [foundation world models detecting manipulation failures](https://arxiv.org/pdf/2603.06987).

## Future occupancy from a real encoder (JEPA → Nav2)

JEPA encoders output latents, but the Nav2 costmap layer and DWB critic consume
`FutureOccupancy`. A trained **occupancy head** bridges the two: attach it to
`ijepa` / `vjepa2` and the runtime publishes predicted occupancy for the next
`horizon` steps.

```bash
ros2 run world_model_py runtime_node --ros-args \
    -p adapter:=ijepa -p occupancy_head:=occupancy_head_ijepa.npz
#   ~/future_occupancy  (cells outside the camera's view are -1 = unknown)
```

How it works (`world_model_py/occupancy_head.py`):

- **Camera-geometry lift.** Every BEV cell is projected into the camera
  (a short pillar of heights above the ground), and the encoder's **patch-token
  map** is sampled there. The geometry is a `CameraModel` (base-frame 3×4
  projection); a real robot builds it from `CameraInfo` + TF.
- **Small BEV CNN.** It combines the lifted features of the current frame, the
  change since the previous frame, and the last ego command, then outputs per-step
  occupancy logits.
- **Training uses torch on a GPU; inference is pure numpy.** The head is a single
  `.npz` (< 1 MB), so the ROS runtime and CI need no torch. Its stored decision
  threshold maps to occupancy 50, matching the costmap's `occupied_threshold`.

Training data is bootstrapped from a seeded simulator (`occupancy_sim`). It
renders camera frames and computes the exact future occupancy plus an
Occ3D-style **camera-visibility mask**. Loss and scores count only cells
visible at the observation time. Train on Colab (free T4 is enough) with
[`notebooks/train_occupancy_head.ipynb`](notebooks/train_occupancy_head.ipynb),
or locally:

```bash
python3 world_model_py/test/train_occupancy_head.py --encoder pixels   # CPU, ~10 min
WM_DEVICE=cuda python3 world_model_py/test/train_occupancy_head.py --encoder ijepa
```

Held-out pooled IoU (visible cells, 16×16 grid @ 0.5 m, dt 0.2 s), GPU-free
`pixels` encoder:

| method | t+1 | t+4 | t+8 | mean |
|---|---|---|---|---|
| `prior` (no image) | 0.06 | 0.06 | 0.05 | 0.05 |
| **head on pixels** | **0.65** | **0.41** | **0.18** | **0.39** |
| `persist-gt` (privileged: true current occupancy held) | 0.87 | 0.55 | 0.30 | 0.54 |

Honest scope: these numbers come from a synthetic world. They validate the
pipeline and the head design, not real-world accuracy. Measured design notes: a head on the
mean-pooled latent, or a dense image→grid MLP, overfits and stays near IoU 0.1.
The fixed geometric lift is what makes the head generalise. At 0.25 m cells the
camera's depth resolution beyond ~4 m (< 1.5 px per cell) caps any method.

### Real data: nuScenes labels from LiDAR + boxes

`--data nuscenes` trains on real `CAM_FRONT` frames (~12 Hz). The labels are
built from the dataset's own LiDAR and 3D boxes by `world_model_py.occupancy_labels`
(dataset-agnostic, so the same code serves a camera + LiDAR rosbag) and
`world_model_py.nuscenes_occ` (a devkit-free nuScenes reader):

- **static structure**: LiDAR returns 0.3–2.5 m above a local ground estimate,
  accumulated over the scene in the world frame. Points inside annotated boxes
  are removed, and a voxel must be hit in ≥ 6 scans, so movers don't smear;
- **agents**: annotated boxes interpolated to `t + k·dt` and rasterised as
  oriented footprints;
- **visibility**: cells a LiDAR ray reached at `t`, within the camera's view
  (the Occ3D `mask_camera` idea).

```bash
# nuScenes v1.0-mini (public, ~4 GB; register + accept the terms at nuscenes.org)
python3 world_model_py/test/train_occupancy_head.py --data nuscenes \
    --nuscenes-root /data/nuscenes --encoder pixels        # or ijepa on a GPU
```

The setup is a 48×48 grid at 0.5 m (24 m ahead, ±12 m), 4 steps of 0.5 s
(2 s), and dilated BEV convolutions, because cars move up to ~20 m in 2 s.

**Results on `v1.0-trainval` blob 01** (85 scenes; scene split 63 / 11 / 11;
12.9 k training frames; I-JEPA encoding + training on a Colab T4 via the Colab
CLI). Held-out pooled IoU on visible cells:

| method | t+0.5 s | t+1 s | t+2 s | mean | **agents only** (mean) |
|---|---|---|---|---|---|
| `prior` | 0.18 | 0.19 | 0.19 | 0.19 | 0.06 |
| head on `pixels` | 0.29 | 0.29 | 0.28 | 0.29 | 0.12 |
| **head on `ijepa`** (ViT-H/14 patch tokens) | **0.32** | **0.31** | **0.31** | **0.31** | **0.15** |
| `persist-gt` (privileged: true current occupancy held) | 0.92 | 0.88 | 0.87 | 0.88 | 0.67 |

*Agents only* removes static structure from both prediction and target, so
only movers and annotated objects count. Going from 7 scenes (`v1.0-mini`:
ijepa 0.23, pixels 0.21) to 63 scenes improves both heads, and I-JEPA leads
throughout: +10 % overall and +28 % on agents. Heads now localise large
parked or stopped vehicles. There is still a wide gap to `persist-gt`, which
reads the labels: monocular range to small or distant agents is the limit at
this data scale.

**A JEPA that runs on a CPU.** LeJEPA ViT-S/16 (44 MB) is small enough for the
[C++ node](world_model_cpp/README.md#jepa-encoders): about 105 ms per frame,
head included, on 4 Xeon threads. On the same 85 scenes and split it beats
`pixels` on the 11 held-out scenes (mean of 3 training seeds; frame sampling and
training precision differ from the table above, so compare only within this one):

| method | pooled IoU | **agents only** | average precision (scene mean) |
|---|---|---|---|
| `prior` | 0.23 | 0.06 | – |
| head on `pixels` | 0.34 | 0.11 | 0.45 |
| **head on LeJEPA** | **0.38** | **0.14** | **0.52** |

The average precision gain is clear (10 of 11 scenes, sign-flip p = 0.003). The
agents gain is less so: LeJEPA wins 9 of 11 scenes but loses `scene-0059` badly
(0.34 vs 0.50), and averaged per scene the two are level (0.143 vs 0.139).
At these IoUs, do not rely on it alone to avoid people.

### Your own robot: train from a rosbag

`--data rosbag` builds training data from any camera + LiDAR recording, ROS 1
`.bag` or rosbag2 (`world_model_py/rosbag_occ.py`, read with the pure-python
`rosbags` library, so no ROS install is needed). It needs no annotation.
Occupancy at `t + k·dt` is the LiDAR returns 0.3–2.0 m above a local ground
estimate from the scans around that time, moved into the robot frame at `t`.
Moving people therefore appear where they really went.

```bash
pip install rosbags pillow
python3 world_model_py/test/train_occupancy_head.py --data rosbag \
    --bags my_run1.bag my_run2/ --grid-cells 48 --grid-res 0.25 --encoder ijepa
# topics are auto-detected by type; override with --image-topic / --lidar-topic /
# --odom-topic / --camera-info-topic, or --camera-intrinsics fx,fy,cx,cy when the
# bag has no CameraInfo
```

Then look at the trained head on a recording, best one it was not trained on:

```bash
ros2 launch world_model_viz occupancy_bag.launch.py \
    bag:=my_run2_ros2 head:=occ_out/occupancy_head_pixels.npz
```

It finds the topics, base frame and frame spacing itself, decodes and resizes the
images, computes the ego motion from the odometry, and opens the same RViz view as the
[demo](#1-see-a-trained-head-at-work-rviz). `ros2 launch … --show-args` lists the
overrides. It plays rosbag2 only: convert a ROS 1 `.bag` with `rosbags-convert`. A head
on a JEPA also needs `model_id:=FILE.gguf` and the
[JEPA build](world_model_runtime/README.md); heads on I-JEPA from PyTorch
(`--encoder ijepa`) do not run here.

What the bag needs:

- a camera (`Image` or `CompressedImage`) and its `CameraInfo`;
- a `PointCloud2` from the LiDAR;
- `nav_msgs/Odometry`;
- the sensor mounts in `/tf_static`.

Messages are decoded with the standard definitions, because real recordings
sometimes store empty or wrong ones.

**Checked against nuScenes.** `test/validate_rosbag_vs_nuscenes.py` converts
nuScenes scenes into plain rosbag2s (`test/nuscenes_to_rosbag.py`) and labels
them both ways:

- the camera model and ego commands recovered from TF / CameraInfo / odometry
  are identical to nuScenes' calibration;
- visibility IoU is 0.90–0.92;
- the annotation-free rosbag labels agree with the box-annotated ones: precision
  0.84–0.98 and recall 0.82–0.90 within ±1 cell, both now and at t + 2 s.

**Tried on a real robot: runs end to end, does not predict well yet.** Recordings
of a walking ANYmal from the [GrandTour](https://grand-tour.leggedrobotics.com/)
dataset (streets, buildings, forest, snow, rail yards, building sites), converted
to rosbag2 from the Hugging Face release. LeJEPA heads trained on more and more of
them, same number of training steps, tested on 5 unseen recordings (36 minutes):

| trained on | mean IoU, 5 unseen recordings |
|---|---|
| `prior` | 0.12 |
| 4 recordings (34 min) | 0.146 (0.138, 0.153) |
| 12 recordings (80 min) | 0.162 (one run) |
| **36 recordings (4 h 20 min)** | **0.191** (0.191, 0.190) |
| ground-truth occupancy now, held constant | 0.65 |

- More recordings help: 36 beat 4 on all five recordings, with both training seeds.
  The size of the gain varies a lot. One recording went from 0.23 to 0.38, three
  gained only 0.01–0.02 (seed means).
- They do not help enough. Tripling the data adds about 0.02, so data alone will
  not close the gap to 0.65. Do not steer a robot with such a head.
- With a LiDAR on the robot, use its map directly. Giving the current LiDAR map to the
  head as an extra input scores 0.653, against 0.646 for holding that map constant
  and 0.652 for a head on the map without the camera (two seeds each; an experiment,
  not in the package). Little moves in most of these recordings: in four of the five,
  most cells the held map gets wrong are off by one 25 cm cell. A busy street is
  the exception, with 30% of the occupied cells more than one cell away after 2 s.
- For your own robot: record where it will work, and hold out a whole recording to
  check. On an earlier 4-recording head, samples from the training recordings scored
  0.24–0.46 and unseen ones 0.11–0.15.
- Three of the five test recordings are from a site not used in training at all. For
  the other two, a recording from the same site was.
- The labels line up with people, bikes and hedges in the camera images, checked by
  eye on a few frames.

What these runs fixed, for any robot:

- Uphill roads were labelled as obstacles. Heights are now measured along gravity,
  and ground may rise up to 15%. This needs an odometry whose z axis points up.
- A legged robot's base frame is its body, about 0.5 m above the ground, while the
  head takes `z = 0` as the ground. The ground height is now measured from the LiDAR
  and the camera model corrected. The log prints it; in undergrowth it can be off by
  0.2 m, so set it with `--ground-z -0.5` if you know it.
- Eight recordings did not fit in 15 GB of RAM. They now peak at 5.4 GB; frames go to
  temporary files in the label cache. `--workers 1` needs the least memory.

GrandTour data is by Frey, Tuna et al.
([arXiv:2602.18164](https://arxiv.org/abs/2602.18164)), CC BY-SA 4.0. No data or
trained head from it is included here.

(SCAND, CC0, was the first candidate. Its bags carry no `CameraInfo` and no
sensor TF, and some carry only raw Velodyne packets, so it would need its own
calibration first.)

**End-to-end in ROS 2 + Nav2.** `test/integration_occupancy_nav2.py` checks
the whole path on real nuScenes frames. It runs `runtime_node` with
`adapter:=ijepa` and the trained head, feeding a standalone `nav2_costmap_2d`
whose only plugin is `world_model_costmap::WorldModelLayer`. For every frame it
checks:

- `FutureOccupancy` has the head's horizon, resolution and origin, with `-1`
  outside the camera's view;
- the grids are identical to the head run offline in numpy;
- the costmap's lethal cells equal the union of the predicted grids.

All 5 frames pass on Jazzy. This check found and fixed a layer bug: obstacles
from a previous prediction stayed lethal after the prediction moved.

```bash
source install/setup.bash
python3 world_model_py/test/integration_occupancy_nav2.py \
    --head occupancy_head_ijepa.npz --nuscenes-root /data/nuscenes --frames 5
```

Build the labels anywhere with a CPU (`--labels-only`, ~7 s per scene), then
encode and train on a GPU. The heads trained on nuScenes data fall under the
nuScenes terms of use (non-commercial). One is
[ready to download](world_model_runtime/README.md#pretrained-head).

### Closed loop in Gazebo: does it help Nav2?

![Per-seed differences against the LiDAR-only baseline](docs/gz_closed_loop.png)

<sub>Each dot is one seed: the same pedestrian crossings with and without the
World Model, compared pairwise. Left: how close the robot came to a pedestrian
(higher means more clearance). Right: time spent in contact (lower is better).</sub>

`world_model_bringup` has a headless Gazebo Harmonic world (`wm_crossing`): a
22 m corridor with crates and four pedestrians crossing it back and forth at
0.5–0.8 m/s. The pedestrians do not react to the robot. The robot carries a
camera and a 16-beam LiDAR. Everything runs on a CPU:

1. **Data.** `gz_crossing.launch.py record:=DIR drive:=300` drives the robot
   along random waypoints and records a rosbag. Four 5-minute bags were recorded.
2. **Head.** `train_occupancy_head.py --data rosbag` trains the head on it (raw
   pixels encoder, CPU). On the held-out bag, mean IoU is 0.59, against 0.67
   for a privileged copy of the true current occupancy and 0.08 for the prior.
3. **Nav2.** `gz_nav.launch.py` runs map-free Nav2: MPPI, NavFn, and rolling
   odom-frame costmaps built from the LiDAR. `world_model:=true` adds the
   `WorldModelLayer` to both costmaps, fed live by `runtime_node` from the
   camera at 5 Hz. Predictions arrive 0.16 s old (median, sim time).
4. **Episodes.** `gz_nav_eval.py` drives the robot 21 m to the end of the
   corridor. The pedestrians stand at the walls until the goal is sent, then
   start after delays drawn from the seed. Every condition therefore meets the
   same crossings. Contacts (robot footprint overlapping a pedestrian) come
   from Gazebo ground truth. Physics runs at 0.3× real time, so the model
   keeps up; the evaluator checks the speed before every episode.

| 15 seeds each | success | episodes with a contact | contacts | contact time | closest approach (mean) | time to goal |
|---|---|---|---|---|---|---|
| baseline (LiDAR obstacle layer) | 15/15 | 14/15 | 23 | 31.3 s | −0.38 m | **48.7 s** |
| + `WorldModelLayer` (every predicted cell `LETHAL`) | 15/15 | 13/15 | 22 | **21.7 s** | **−0.19 m** | 52.9 s |
| + `WorldModelLayer` (graded `step_costs`) | 15/15 | 13/15 | 21 | 23.9 s | −0.28 m | 50.0 s |
| + `WorldModelTimeCritic` (MPPI, time-indexed; LiDAR-only costmaps) | 15/15 | 13/15 | **20** | 25.1 s | −0.24 m | **48.2 s** |

(Closest approach is the surface-to-surface distance; negative means overlap.)

**It does not prevent contacts here, but encounters are milder.** These
pedestrians walk into the robot no matter what, and almost every episode has a
contact in every condition. The comparison is paired per seed:

- **Clearance improves with the all-`LETHAL` layer.** The closest approach is
  0.19 m larger on average, and larger on 13 of 15 seeds (sign test p = 0.01).
  It costs time: the robot is 4.2 s slower on average.
- **The graded layer shows the same direction, more weakly.** Clearance is
  +0.10 m (p = 0.61) and contact time 0.5 s shorter (p = 0.09). Neither is
  significant.
- **The head forecasts pedestrians only weakly.** On the held-out bag it marks
  19% of the cells pedestrians will occupy 1.5 s ahead, against 3% for the
  current LiDAR view. That is a real gain, but most future pedestrian
  positions are still missed.
- **False alarms are rare.** Only 0.4 predicted cells per frame lie 0.5 m or
  more from any real obstacle.

**An earlier version of this evaluation was wrong.** The pedestrians' start
delays counted from when their control process launched, so the same seed did
not give the same crossings in every condition. That version showed the layer
making things worse (26 contacts against 7), which was an artifact. Pedestrians
now start with the goal. In the same flawed setup, two runs of the identical
baseline gave 6/15 and 13/15 episodes with a contact.

- **The time-indexed critic keeps the robot's pace.** A 2 s union of
  predictions stamped into a costmap loses *when* each cell will be occupied.
  `world_model_mppi_critics::WorldModelTimeCritic` instead checks the MPPI
  trajectory point reached at time t against the prediction for t. With it,
  clearance is +0.14 m (larger on 11 of 15 seeds, p = 0.12) at no time cost
  (−0.5 s), but contacts are not significantly fewer.

**What limits the head.** We tried the encoder first, then temporal context.
All numbers are on the held-out bag. Pedestrian recall is the share of cells
a pedestrian will occupy 1.5 s ahead that the head predicts.

| head | map IoU | pedestrian recall, 1.5 s | runtime |
|---|---|---|---|
| I-JEPA ViT-H, previous frame 0.5 s back | 0.45 | 10.6% | 4.2 s/frame (CPU) |
| raw pixels, previous frame 0.5 s back | 0.55 | 11.6% | 0.45 s/frame |
| raw pixels, previous frame 0.1 s back | 0.58 | 14.6% | 0.45 s/frame |
| raw pixels, previous frame 0.2 s back | 0.59 | 17.0% | 0.45 s/frame |
| **raw pixels, frames 0.1, 0.2 and 0.4 s back** (`--prev-offsets 1,2,4`) | **0.59** | **22.8%** | 0.45 s/frame |

- **I-JEPA does not help here.** Gazebo's flat-shaded images and I-JEPA's
  16×16 token grid give it nothing over raw pixels, and it is 9× slower.
- **Temporal context helps.** Several earlier frames (`prev_offsets`) raise
  pedestrian recall by a third over the best single-frame head.
- **Better recall did not carry over to the closed loop.** With that head
  (15 paired seeds, RTF 0.12, so the head gets every 0.1 s frame):

  | | success | episodes with a contact | contacts | closest approach (mean) | time to goal |
  |---|---|---|---|---|---|
  | baseline | 15/15 | 13/15 | 19 | −0.28 m | 47.4 s |
  | + layer, all `LETHAL` | 14/15 | 11/15 | 16 | −0.15 m | 49.9 s |
  | + time-indexed critic | 15/15 | 13/15 | 17 | −0.23 m | 47.3 s |

  - The layer still trends towards more clearance (+0.13 m, 10/15 seeds,
    p = 0.30) and costs time (+2.4 s, slower on 12/15, p = 0.035).
  - The one failure is the all-`LETHAL` global costmap blocking the corridor.
  - The critic shows no effect.
  - The same baseline gave 23 contacts in the earlier run, so run-to-run
    spread is as large as these effects.

```bash
# world + data collection (headless; CPU only)
ros2 launch world_model_bringup gz_crossing.launch.py record:=/data/gz/run0 drive:=300 seed:=0
python3 world_model_py/test/train_occupancy_head.py --data rosbag \
    --bags /data/gz/run0 /data/gz/run1 /data/gz/run2 /data/gz/run3 --encoder pixels --out gz_head
# closed loop: baseline vs + WorldModelLayer / + WorldModelTimeCritic, same seeds
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/gz_nav_eval.py \
    --episodes 15 --conditions baseline,wm_lethal,wm,wm_critic --head gz_head/occupancy_head_pixels.npz \
    --out gz_eval.json --ros-args -p use_sim_time:=true
```

**The C++ node in the same loop.** `wm_runtime:=cpp` (`gz_nav_eval.py --runtime
cpp`) serves the head from
[`occupancy_node`](world_model_runtime/README.md) instead of `runtime_node` +
`bag_relay`. Same head, same seeds, all-`LETHAL` layer, on a 4-core 2.1 GHz Xeon:

| runtime | Gazebo speed | seeds | success | contacts | time to goal | predictions | prediction age (median, sim time) |
|---|---|---|---|---|---|---|---|
| Python | 0.3× | 6 | 6/6 | 7 | 47.0 s | 5.0 Hz | 0.108 s |
| **C++** | 0.3× | 6 | 6/6 | 8 | 48.8 s | 5.0 Hz | **0.008 s** |
| Python | 1× (real time) | 3 | 3/3 | 5 | 50.2 s | 2.9 Hz | 0.46 s |
| **C++** | 1× (real time) | 3 | 3/3 | 4 | 49.5 s | **5.0 Hz** | **0.03 s** |

The C++ node keeps the head's 5 Hz in real time, where the Python nodes drop
40% of the frames. At 0.3× speed it used 4% of one core and 49 MB, against 56%
and 194 MB. It does not change how well the robot avoids people: the prediction
is the same, and these few seeds show no difference in contacts. (This head was
retrained with 10 epochs, IoU 0.44, so do not compare with the tables above.)

**LeJEPA in the same loop.** The C++ node with the real LeJEPA weights
(`model_id:=….gguf`, 4 encoder threads) against `pixels`, run back to back on the
same machine. Both heads were trained on the same bags with 10 epochs:

| encoder | IoU on held-out bag segments | Gazebo speed | seeds | success | contacts | time to goal | predictions | prediction age (median, sim time) |
|---|---|---|---|---|---|---|---|---|
| LeJEPA | 0.40 | 0.3× | 6 | 6/6 | 8 | 48.2 s | 5.0 Hz | 0.04 s |
| `pixels` | 0.44 | 0.3× | 6 | 6/6 | 8 | 47.5 s | 5.0 Hz | 0.008 s |
| LeJEPA | 0.40 | 1× (real time) | 3 | 3/3 | 4 | 52.4 s | 4.0–4.8 Hz | 0.21–0.29 s |
| `pixels` | 0.44 | 1× (real time) | 3 | 3/3 | 4 | 58.3 s | 5.0 Hz | 0.04 s |

It runs reliably, but as with I-JEPA it does not help on Gazebo's flat-shaded
images, and with Gazebo and Nav2 on the same 4 cores it falls slightly short of
5 Hz. Contacts are the same, and too few to show a small difference. Use `pixels`
in simulation or when the CPU is busy. On real camera images LeJEPA is the one to
try, as it won on [nuScenes](#real-data-nuscenes-labels-from-lidar--boxes): compare
both on your own data.

Making this loop run turned up three bugs in the `WorldModelLayer`, all fixed:

- it ignored the grids' frame;
- on a costmap finer than the grid, it marked only each cell's centre;
- after a costmap clear (a Nav2 recovery) it never reported itself current
  again, so every later plan failed. The tables above the C++ comparison predate
  this fix, so a run that needed a recovery could not finish.

`integration_occupancy_nav2.py` now checks the TF path too.

## Nav2 avoidance preview (predicted occupancy → detour)

![World Model predicted occupancy steers around the lethal union](docs/nav2_avoidance.gif)

<sub>**Predicted occupancy → avoid.** The dummy World Model imagines a moving
obstacle blob; `costmap_preview_node` shows the lethal union that
`world_model_costmap::WorldModelLayer` would stamp into Nav2, and
`avoidance_demo_node` picks a detour path that misses it (naive straight in red,
safe arc in green). GPU-free, no Gazebo.</sub>

```bash
ros2 launch world_model_bringup nav2_avoidance_demo.launch.py
```

Honest scope: this previews the **costmap layer** logic in RViz; for a **live Nav2
stack** (loopback sim, not Gazebo) with both plugins loaded:

```bash
sudo apt install ros-jazzy-nav2-loopback-sim   # once
ros2 launch world_model_bringup nav2_loopback_world_model.launch.py use_rviz:=false
# optional headless smoke:
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/smoke_nav2_loopback.py
```

For trajectory *ranking* by model risk, see the scorer mock below. For a **compiled
DWB critic**, see
[world_model_dwb_critics/README.md](world_model_dwb_critics/README.md).

## Nav2 trajectory scoring (mock)

![Nav2 trajectory scoring by World Model risk](docs/nav2_scoring.gif)

<sub>A fan of candidate paths from the robot, coloured by model-based risk
(green = safe → red = risky); the safest is highlighted and the robot follows
it. Real scorer output (`path_to_action` + `dummy.score_trajectory`).</sub>

Rank candidate paths by model-based risk before the robot commits to one — a
mock of a Nav2 controller critic (a service today, a compiled `nav2_core`
plugin later). Each path becomes a body-frame action sequence and is scored by
the World Model; the safest wins.

```bash
ros2 launch world_model_nav2 scorer_demo.launch.py
# straight  risk=0.129
# fast      risk=0.213
# swerve    risk=0.165
# -> safest: straight
```

Service `~/score_trajectories` (`world_model_msgs/srv/ScoreTrajectories`) takes
`nav_msgs/Path[]` and returns a risk per path plus the safest index; scored
paths are published as risk-coloured (green→red) markers for RViz.

For the **production path**, `world_model_costmap` is a *compiled*
`nav2_costmap_2d::Layer` that stamps the model's predicted `FutureOccupancy`
straight into the Nav2 costmap — so any planner/controller avoids predicted
obstacles. See [world_model_costmap/README.md](world_model_costmap/README.md).
`world_model_dwb_critics` adds the same rule as a `dwb_core::TrajectoryCritic`
for DWB local planners.

## Roadmap (90-day MVP)

- **0–30d (this scaffold):** msgs, adapter SDK, dummy + remote adapters,
  lifecycle node, CLI, HTML smoke/bench report — **all GPU-free**. ✅
- **31–60d:** JEPA latent adapter (image→latent→surprise) ✅, RViz imagination
  markers ✅, rosbag2 replay demo ✅, counterfactual replay demo ✅, Nav2
  avoidance preview ✅.
- **61–90d:** rosbag2 → LeRobotDataset converter ✅ (optional `lerobot` loader
  validation ✅), Nav2 trajectory-scoring mock ✅, compiled Nav2 costmap layer ✅,
  compiled DWB critic ✅, remote adapter + reference server (Cosmos/DreamZero-ready)
  ✅, benchmark dashboard. VLA Zoo / Walking Zoo — out of scope for now.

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
