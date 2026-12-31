# Your own robot: train from a rosbag

`--data rosbag` builds training data from any camera + LiDAR recording, ROS 1
`.bag` or rosbag2 (`world_model_py/rosbag_occ.py`, read with the pure-python
`rosbags` library, so no ROS install is needed). It needs no annotation.
Occupancy at `t + k·dt` is the LiDAR returns 0.3–2.0 m above a local ground
estimate from the scans around that time, moved into the robot frame at `t`.
Moving people therefore appear where they really went. Install the Python packages
[first](install.md#python-packages-for-training).

```bash
# rosbags, pillow and torch in a virtual environment: see install.md
~/wm_venv/bin/python world_model_py/test/train_occupancy_head.py --data rosbag \
    --bags my_run1.bag my_run2/ --grid-cells 48 --grid-res 0.25 --encoder ijepa
# topics are auto-detected by type; override with --image-topic / --lidar-topic /
# --odom-topic / --camera-info-topic, or --camera-intrinsics fx,fy,cx,cy when the
# bag has no CameraInfo
```

With a 3D LiDAR on the robot, first try the
[LiDAR forecast on your recording](../world_model_runtime/README.md#on-your-own-recording):
it needs no training, and predicts better than our camera heads.

Then look at the trained head on a recording, best one it was not trained on:

```bash
ros2 launch world_model_viz occupancy_bag.launch.py \
    bag:=my_run2_ros2 head:=occ_out/occupancy_head_pixels.npz
```

It finds the topics, base frame and frame spacing itself, decodes and resizes the
images, computes the ego motion from the odometry, and opens the same RViz view as the
[demo](../README.md#1-see-a-trained-head-at-work-rviz). `ros2 launch … --show-args` lists the
overrides. It plays rosbag2 only: convert a ROS 1 `.bag` with `rosbags-convert`. A head
on a JEPA also needs `model_id:=FILE.gguf` and the
[JEPA build](../world_model_runtime/README.md); heads on I-JEPA from PyTorch
(`--encoder ijepa`) do not run here.

What the bag needs:

- a camera (`Image` or `CompressedImage`) and its `CameraInfo`;
- a `PointCloud2` from the LiDAR;
- `nav_msgs/Odometry`;
- the sensor mounts in `/tf_static`.

Record at least 2 minutes in total; hours are better. With 4 or more recordings,
whole recordings are held out to measure the accuracy. With fewer, parts of the same
recordings are, so the printed score looks better than it will be in a new place.

Messages are decoded with the standard definitions, because real recordings
sometimes store empty or wrong ones.

## Checked against nuScenes

`test/validate_rosbag_vs_nuscenes.py` converts
nuScenes scenes into plain rosbag2s (`test/nuscenes_to_rosbag.py`) and labels
them both ways:

- the camera model and ego commands recovered from TF / CameraInfo / odometry
  are identical to nuScenes' calibration;
- visibility IoU is 0.90–0.92;
- the annotation-free rosbag labels agree with the box-annotated ones: precision
  0.84–0.98 and recall 0.82–0.90 within ±1 cell, both now and at t + 2 s.

## Results on a real robot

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
