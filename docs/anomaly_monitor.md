# Runtime anomaly / OOD monitor

![runtime anomaly monitor flagging an unexpected event on real robot footage](hero.gif)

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

Without `adapter:=ijepa` the demo runs on the `dummy` adapter, which only checks the
wiring: its surprise is constant, so it never raises a flag.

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
