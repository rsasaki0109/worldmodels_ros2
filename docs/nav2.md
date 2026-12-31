# Nav2

## Avoid moving people on your own robot

For a robot that already runs Nav2 on ROS 2 Jazzy with the **MPPI controller** and has a
**3D LiDAR**. Nothing to train. The robot then plans around where people are about to be.

> This does not keep people safe. In our simulation it made contacts rarer, not
> impossible ([results](gazebo_closed_loop.md#with-the-lidar-forecast)), and we have not
> tested it on a real robot. Keep your safety scanner, speed limits and emergency stop, and
> try it at low speed first.

**What to expect.** We ran the commands and parameters of this page in our Gazebo world, on top
of Nav2's own default controller parameters (`nav2_bringup` 1.3.14), with pedestrians who walk
straight and never give way:

| 15 seeds each | success | episodes with a contact | contact time | closest approach (mean) | time to goal |
|---|---|---|---|---|---|
| Nav2 defaults | 15/15 | 11/15 | 19.1 s | −0.19 m | 49.6 s |
| **with this page** | 15/15 | **3/15** | **5.0 s** | **+0.30 m** | 50.8 s |

Contact time is shorter on 10 seeds and longer on 2 (sign test p = 0.04; measure and test fixed
before the runs). With people who stop and turn abruptly, expect less: 20 to 12 of 30 episodes
with our own controller parameters.

### 1. Look at a recording first

[See the forecast on a rosbag2 of your robot](../world_model_runtime/README.md#on-your-own-recording).
If people get cells ahead of them there, go on. Note the line it prints at the start: it has
the LiDAR topic, the frames and the height of the ground that step 3 needs.

### 2. Build two packages

In the workspace of your robot:

```bash
git clone https://github.com/rsasaki0109/worldmodels_ros2 src/worldmodels_ros2
rosdep install --ignore-src -y --from-paths src/worldmodels_ros2/world_model_{msgs,cpp,runtime,mppi_critics}
colcon build --packages-up-to world_model_runtime world_model_mppi_critics
source install/setup.bash
```

Nav2 has to start from a terminal with this workspace sourced, or it does not find the plugin.

### 3. Start the forecast

```bash
ros2 run world_model_runtime lidar_forecast_node --ros-args \
    -r points:=/lidar/points \
    -p change_rate:=0.3
```

`/lidar/points` is your LiDAR topic. Add what differs on your robot:

| add | if |
|---|---|
| `-p fixed_frame:=...` | the odometry frame is not `odom` |
| `-p occupancy_frame:=...` | the robot frame is not `base_link` |
| `-p ground_height:=-0.25` | that frame is above the ground, here by 0.25 m |
| `-p min_range:=0.6` | the LiDAR sees parts of the robot farther than 0.3 m from that frame |
| `-p use_sim_time:=true` | you run a simulation |

### 4. Add the critic to Nav2

In your Nav2 parameters, add `WorldModelTimeCritic` to the list of critics, and its settings
next to those of the others. Leave the rest as it is, the obstacle layers too:

```yaml
controller_server:
  ros__parameters:
    FollowPath:                    # your MPPI controller
      critics: [
        "ConstraintCritic", "CostCritic", "GoalCritic",
        "GoalAngleCritic", "PathAlignCritic", "PathFollowCritic",
        "PathAngleCritic", "PreferForwardCritic",
        "WorldModelTimeCritic"]    # new; the others are Nav2's defaults
      WorldModelTimeCritic:
        enabled: true
        topic: /world_model_runtime/future_occupancy
        by_probability: true
        occupied_threshold: 5
        cost_weight: 150.0
        radius: 0.55               # radius of your robot + 0.25 m
```

The forecast reaches 2 s ahead. MPPI looks `time_steps` × `model_dt` ahead: keep that at 2 s
or more (Nav2's default is 2.8 s).

### 5. Check that it works

With Nav2 active and the robot standing still:

```bash
ros2 topic hz /world_model_runtime/future_occupancy      # as fast as the LiDAR
ros2 topic info /world_model_runtime/future_occupancy    # Subscription count: 1 or more
ros2 run world_model_viz occupancy_marker_node --ros-args \
    -p frame_id:=base_link -p threshold:=3 -p min_alpha:=0.0
```

The last one shows the forecast in RViz (add a `MarkerArray` on `/world_model_viz/imagination`;
build `world_model_viz` for it, and use the `occupancy_frame` of step 3). Let someone walk
past: the cells should run ahead of them, green to red.

| what you see | likely cause |
|---|---|
| no messages, and a warning that TF does not connect the frames | `fixed_frame` or `occupancy_frame` is wrong, or the LiDAR is not in TF |
| no messages, no warning | wrong LiDAR topic |
| Nav2 does not start: `WorldModelTimeCritic` does not exist | the workspace was not sourced before Nav2 |
| no subscription | the critic is not in the `critics` list of the controller in use |
| messages arrive, but the robot ignores them | the forecast is older than `max_age` (1 s): the clocks of the LiDAR and of Nav2 differ, or `use_sim_time` is not the same everywhere |
| cells all over the floor, or around the robot | `ground_height`, or `min_range` |
| the robot waits too long | lower `cost_weight` or `radius` |

With DWB instead of MPPI, use [`world_model_dwb_critics`](../world_model_dwb_critics/README.md),
which we have not tested in closed loop with the LiDAR. Do not use the costmap layer with
every predicted cell `LETHAL`: in our test the robot gave up in 10 of 15 runs.

## Nav2 avoidance preview (predicted occupancy → detour)

![World Model predicted occupancy steers around the lethal union](nav2_avoidance.gif)

<sub>**Predicted occupancy → avoid.** The dummy World Model imagines a moving
obstacle blob; `costmap_preview_node` shows the lethal union that
`world_model_costmap::WorldModelLayer` would stamp into Nav2, and
`avoidance_demo_node` picks a detour path that misses it (naive straight in red,
safe arc in green). GPU-free, no Gazebo.</sub>

```bash
ros2 launch world_model_bringup nav2_avoidance_demo.launch.py
```

Honest scope: this previews the **costmap layer** logic in RViz; for a **live Nav2
stack** (loopback sim, not Gazebo) with both plugins loaded
([install everything](install.md#everything-nav2-plugins-gazebo-all-demos) first):

```bash
ros2 launch world_model_bringup nav2_loopback_world_model.launch.py use_rviz:=false
# optional headless smoke:
python3 $(ros2 pkg prefix world_model_bringup)/share/world_model_bringup/scripts/smoke_nav2_loopback.py
```

For trajectory *ranking* by model risk, see the scorer mock below. For a **compiled
DWB critic**, see
[world_model_dwb_critics/README.md](../world_model_dwb_critics/README.md).

## Nav2 trajectory scoring (mock)

![Nav2 trajectory scoring by World Model risk](nav2_scoring.gif)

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
obstacles. See [world_model_costmap/README.md](../world_model_costmap/README.md).
`world_model_dwb_critics` adds the same rule as a `dwb_core::TrajectoryCritic`
for DWB local planners.

## End-to-end check with a real encoder

`test/integration_occupancy_nav2.py` checks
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
