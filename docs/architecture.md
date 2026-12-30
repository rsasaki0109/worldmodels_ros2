# Architecture

## Data flow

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

## Interfaces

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

![image vs video World Model surprise on the same stream](jepa_compare.gif)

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
pip install --break-system-packages torch "transformers>=4.40"   # why: install.md

ros2 launch world_model_bringup dummy_runtime.launch.py \
    adapter:=ijepa model_id:=facebook/ijepa_vith14_1k
ros2 topic echo /world_model_runtime/risk_score    # surprise per frame
```

Verified on a 16 GB GPU (GPU): I-JEPA ViT-H/14, fp16, 1280-d
latents — identical frames ≈ 0 surprise, a changed frame ≈ 0.65. torch and
transformers are **optional**: imported lazily, so `dummy`/`remote` and CI need
neither.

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
