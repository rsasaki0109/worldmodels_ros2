# rosbag2 → robot-learning dataset

Turn a recording into a LeRobot-compatible dataset — **no GPU**. The image
topic is the master clock; state/action are nearest-neighbour joined to each
frame (header stamp when present) and matches outside `--tol-ms` are dropped.
It needs `ffmpeg` and `pyarrow` ([install](install.md#optional-parts)).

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
