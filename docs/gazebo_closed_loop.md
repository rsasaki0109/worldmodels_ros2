# Closed loop in Gazebo: does it help Nav2?

`world_model_bringup` has a headless Gazebo Harmonic world (`wm_crossing`): a
22 m corridor with crates and four pedestrians crossing it back and forth at
0.5–0.8 m/s. The pedestrians do not react to the robot. The robot carries a
camera and a 16-beam LiDAR.

## With the LiDAR forecast

[`lidar_forecast_node`](../world_model_runtime/README.md#lidar_forecast_node) needs no
head and no training. It prevents most contacts with pedestrians who walk straight, and
some of those with pedestrians who stop and turn abruptly. We recommend `critic_prob`
([below](#the-forecast-with-probabilities)): the same protection with less delay.

### Pedestrians who walk straight

15 seeds, 0.3× speed, every condition in one session; the
measure and the test were fixed before the runs:

| 15 seeds each | success | episodes with a contact | contacts | contact time | closest approach (mean) | time to goal |
|---|---|---|---|---|---|---|
| baseline (LiDAR obstacle layer) | 15/15 | 14/15 | 21 | 24.8 s | −0.35 m | **48.8 s** |
| **LiDAR forecast + `WorldModelTimeCritic`** | 15/15 | **2/15** | **2** | **3.0 s** | **+0.15 m** | 64.7 s |
| the same, but nothing is taken to move (control) | 15/15 | 14/15 | 22 | 25.0 s | −0.24 m | 49.8 s |
| LiDAR forecast + `WorldModelLayer`, all `LETHAL` | **5/15** | 11/15 | 16 | 21.6 s | −0.09 m | 69.9 s |
| camera head + `WorldModelTimeCritic` | 15/15 | 14/15 | 23 | 30.2 s | −0.35 m | 48.8 s |
| camera head + `WorldModelLayer`, all `LETHAL` | 15/15 | 13/15 | 23 | 27.7 s | −0.29 m | 50.3 s |

- **With the time-indexed critic, contact time is shorter on all 14 seeds where the
  baseline had a contact** (sign test p = 0.0001).
- **It is the forecast that helps.** The control, added after seeing the first result,
  gives the critic the same LiDAR map without motion, and is no better than the baseline.
- **It costs time**: 16 s more on average (slower on 13 of 15 seeds, p = 0.007).
- **Do not use it with the all-`LETHAL` layer.** Nav2 gave up in 10 of 15 episodes
  (its time to goal is the mean of the other 5). The graded layer was not tested.

**This world suits the method.** Its pedestrians walk straight at a constant speed, which is
just what the node assumes, and turn only at the walls. The next section takes that away. On
[real recordings](../world_model_runtime/README.md#lidar_forecast_node) the forecast is
better than the held map, but by less. It has not been tested on a real robot. The
camera head here is a weak one (IoU 0.44) and sees only ahead; the LiDAR sees all around.

```bash
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/gz_nav_eval.py \
    --episodes 15 --conditions baseline,wm_critic --runtime lidar \
    --out gz_eval_lidar.json --ros-args -p use_sim_time:=true
```

### Pedestrians who stop, turn and change speed

The same comparison with `--ped-motion irregular`: the pedestrians stop, change speed and
direction, and turn back, all abruptly and at random times. "It goes on as it did" is then
wrong by more than 0.5 m in 19% of moments after 1 s, and in 60% after 2 s. 30 new seeds;
the measure (contact time) and the test were fixed before the runs:

| 30 seeds each | success | episodes with a contact | contacts | contact time | closest approach (mean) | time to goal |
|---|---|---|---|---|---|---|
| baseline (LiDAR obstacle layer) | 30/30 | 20/30 | 25 | 41.6 s | −0.10 m | 48.9 s |
| LiDAR forecast, `critic` | 30/30 | 12/30 | 14 | 15.6 s | +0.09 m | 48.9 s |
| **LiDAR forecast with probabilities, `critic_prob`** | 30/30 | 12/30 | 13 | 10.5 s | +0.13 m | 50.2 s |
| `critic` with the weight of `critic_prob` (control) | 30/30 | 12/30 | 14 | 14.4 s | +0.08 m | 49.9 s |

- **The forecast still helps, but less than with straight walkers.** With `critic_prob`,
  contact time is shorter than the baseline's on 18 seeds and longer on 4 (sign test
  p = 0.004), and with `critic` as well (18 and 4).
- **Probabilities make no difference to contacts here**: shorter than with `critic` on 8
  seeds, longer on 7.
- An earlier run of `critic` on 15 other seeds was too small to show this: 5 seeds shorter,
  4 longer, 9 to 4 episodes with a contact. Over all 45 seeds it is 23 and 8 (p = 0.01).

With Nav2's default controller parameters, and straight walkers, `critic_prob` helps as well:
[numbers](nav2.md#avoid-moving-people-on-your-own-robot).

These pedestrians never avoid the robot, and change more abruptly than most people do.

### The forecast with probabilities

`wm_mode:=critic_prob` lets the forecast allow for people who stop, turn or set off again
([`change_rate`](../world_model_runtime/README.md#lidar_forecast_node)), and lets the critic
weight each cell by its probability. **With straight walkers it removes most of the delay**:

| straight walkers, 15 seeds each | episodes with a contact | contact time | closest approach (mean) | time to goal |
|---|---|---|---|---|
| baseline | 14/15 | 24.8 s | −0.35 m | 48.8 s |
| `critic` | 2/15 | 3.0 s | +0.15 m | 64.7 s |
| **`critic_prob`** | 3/15 | 2.5 s | +0.39 m | **51.4 s** |
| `critic` with the weight of `critic_prob` (control) | 5/15 | 6.5 s | +0.09 m | 61.7 s |

It reaches the goal sooner than `critic` on 14 of 15 seeds (p = 0.001), and
sooner than the control on 12 of 15 (p = 0.04). Contact time does not differ from either. Time was not the main measure, and the control was
added after seeing part of this result. The first two rows are from an earlier session, with
the same seeds. The weight (150) was chosen on 8 other seeds, and `change_rate` on real
recordings, not in Gazebo.

```bash
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/gz_nav_eval.py \
    --episodes 30 --first-seed 201 --conditions baseline,wm_critic,wm_critic_prob \
    --runtime lidar --ped-motion irregular \
    --out gz_eval_irregular.json --ros-args -p use_sim_time:=true
```

## With a camera head

![Per-seed differences against the LiDAR-only baseline](gz_closed_loop.png)

<sub>Each dot is one seed: the same pedestrian crossings with and without the
World Model, compared pairwise. Left: how close the robot came to a pedestrian
(higher means more clearance). Right: time spent in contact (lower is better).</sub>

Everything runs on a CPU:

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

**The camera head does not prevent contacts here, but encounters are milder.** These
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

First [install everything and the Python packages for
training](install.md#everything-nav2-plugins-gazebo-all-demos).

```bash
# world + data collection: four drives of 5 minutes (headless; CPU only)
mkdir -p ~/gz
for i in 0 1 2 3; do
    ros2 launch world_model_bringup gz_crossing.launch.py record:=$HOME/gz/run$i drive:=300 seed:=$i
done
~/wm_venv/bin/python world_model_py/test/train_occupancy_head.py --data rosbag \
    --bags ~/gz/run0 ~/gz/run1 ~/gz/run2 ~/gz/run3 --encoder pixels --out gz_head
# closed loop: baseline vs + WorldModelLayer / + WorldModelTimeCritic, same seeds
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/gz_nav_eval.py \
    --episodes 15 --conditions baseline,wm_lethal,wm,wm_critic --head gz_head/occupancy_head_pixels.npz \
    --out gz_eval.json --ros-args -p use_sim_time:=true
```

The four drives take about 20 minutes and 2 GB. The evaluation takes about 3.5 minutes
per episode on a 4-core CPU, so 15 episodes of 4 conditions take about 3.5 hours. It
continues where it stopped if you start it again with the same `--out`.

For a quick try without recording or training, use the head that ships for the demo and
one episode: `--episodes 1 --head world_model_viz/demo/occupancy_head_gz.npz`.

**The C++ node in the same loop.** `wm_runtime:=cpp` (`gz_nav_eval.py --runtime
cpp`) serves the head from
[`occupancy_node`](../world_model_runtime/README.md) instead of `runtime_node` +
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
try, as it won on [nuScenes](occupancy.md#real-data-nuscenes-labels-from-lidar--boxes): compare
both on your own data.

Making this loop run turned up three bugs in the `WorldModelLayer`, all fixed:

- it ignored the grids' frame;
- on a costmap finer than the grid, it marked only each cell's centre;
- after a costmap clear (a Nav2 recovery) it never reported itself current
  again, so every later plan failed. The tables above the C++ comparison predate
  this fix, so a run that needed a recovery could not finish.

`integration_occupancy_nav2.py` now checks the TF path too.
