# Install

Tested from an empty Ubuntu 24.04 with ROS 2 Jazzy (`ros-jazzy-desktop` and
`ros-dev-tools`, [official guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)).
Open a terminal with ROS in it:

```bash
source /opt/ros/jazzy/setup.bash
git clone https://github.com/rsasaki0109/worldmodels_ros2
cd worldmodels_ros2
```

## Demo and viewer only

Needs nothing beyond ROS 2 desktop, and builds in about a minute:

```bash
colcon build --packages-up-to world_model_viz
source install/setup.bash
```

## Everything: Nav2 plugins, Gazebo, all demos

```bash
sudo apt update
sudo rosdep init      # once per machine; an error that it already exists is fine
rosdep update
rosdep install --from-paths . --ignore-src -y
colcon build
source install/setup.bash
```

## Python packages for training

Training does not need ROS. Ubuntu 24.04 does not let `pip` install into the system
Python, so use a virtual environment. PyTorch makes it about 6 GB:

```bash
sudo apt install python3-venv
python3 -m venv ~/wm_venv
~/wm_venv/bin/pip install rosbags pillow torch
```

Then run the training scripts with `~/wm_venv/bin/python`. If `pip` complains that
`launch-ros` or other ROS packages miss `pyyaml`, ignore it: it sees the ROS packages
of this terminal, which training does not use.

## Optional parts

ROS nodes run on the system Python, so what they import has to be installed there.
`--break-system-packages` is how `pip` asks you to confirm that:

| for | install |
|---|---|
| [LeRobot export](dataset_export.md) | `pip install --break-system-packages "pyarrow<26"` |
| `ijepa` / `vjepa2` adapters in ROS nodes | `pip install --break-system-packages torch "transformers>=4.40"` |

(`pip` itself: `sudo apt install python3-pip`.)

LeJEPA in the C++ node needs no Python packages, only a
[build option](../world_model_cpp/README.md#jepa-encoders).
