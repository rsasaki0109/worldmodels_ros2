# Nav2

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
