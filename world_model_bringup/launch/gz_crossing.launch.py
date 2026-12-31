"""Headless Gazebo crossing world + ros_gz bridge + sensor TF + walking peds.

    ros2 launch world_model_bringup gz_crossing.launch.py

Topics: /camera/image_raw, /camera/camera_info, /lidar/points, /odom, /tf,
/tf_static, /ground_truth/peds; drive with /cmd_vel. Runs on a CPU-only box
(software rendering): --headless-rendering.

Collect a training rosbag (JPEG images, for ``train_occupancy_head.py --data rosbag``):

    ros2 launch world_model_bringup gz_crossing.launch.py record:=$HOME/gz/run0 drive:=300 seed:=0

``drive:=N`` wanders the robot around for N s of sim time (gz_data_drive.py);
``record:=DIR`` records camera (compressed), camera_info, LiDAR, odom, TF and
the ped ground truth to DIR. The launch shuts down when the drive finishes.
"""
import os
import shutil
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, OpaqueFunction,
                            SetEnvironmentVariable, Shutdown, TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

RECORD_TOPICS = ["/camera/image_raw/compressed", "/camera/camera_info", "/lidar/points", "/odom",
                 "/tf", "/tf_static", "/ground_truth/peds"]


def _optional(context, share):
    out = []
    record = LaunchConfiguration("record").perform(context)
    drive = LaunchConfiguration("drive").perform(context)
    rtf = float(LaunchConfiguration("rtf").perform(context))
    if rtf != 1.0:   # slower than real time: CPU headroom for Nav2 + a world model
        # retried until Gazebo confirms: the world may not serve the call yet
        call = ("gz service -s /world/wm_crossing/set_physics --reqtype gz.msgs.Physics "
                "--reptype gz.msgs.Boolean --timeout 3000 "
                f"--req 'max_step_size: 0.004, real_time_factor: {rtf}'")
        out.append(TimerAction(period=2.0, actions=[ExecuteProcess(cmd=[
            "bash", "-c", f"for i in $(seq 30); do {call} | grep -q 'data: true' && "
                          f"echo 'real_time_factor set to {rtf}' && exit 0; sleep 1; done; "
                          "echo 'FAILED to set real_time_factor' >&2; exit 1"], output="screen")]))
    if record:
        # without the images or the recorder the drive is useless: stop, don't go on
        stop = lambda what: Shutdown(reason=f"{what} exited")  # noqa: E731
        out.append(Node(package="image_transport", executable="republish", name="camera_compress",
                        parameters=[{"use_sim_time": True, "in_transport": "raw", "out_transport": "compressed"}],
                        remappings=[("in", "/camera/image_raw"), ("out/compressed", "/camera/image_raw/compressed")],
                        on_exit=stop("the image compressor")))
        ros2 = [sys.executable, shutil.which("ros2") or "ros2"]
        out.append(ExecuteProcess(cmd=ros2 + ["bag", "record", "-s", "sqlite3", "-o", record] + RECORD_TOPICS,
                                  output="screen", on_exit=stop("the recorder")))
    if drive:
        # the drive ends the run: shut everything down (closes the bag cleanly)
        out.append(ExecuteProcess(cmd=[sys.executable, os.path.join(share, "scripts", "gz_data_drive.py"),
                                       "--duration", drive, "--seed", LaunchConfiguration("seed").perform(context),
                                       "--ros-args", "-p", "use_sim_time:=true"],
                                  output="screen", on_exit=Shutdown(reason="drive done")))
    return out


def generate_launch_description():
    share = get_package_share_directory("world_model_bringup")
    gz_dir = os.path.join(share, "gazebo")
    world = os.path.join(gz_dir, "wm_crossing.sdf")
    sim = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("record", default_value="", description="rosbag output dir (empty: no recording)"),
        DeclareLaunchArgument("drive", default_value="", description="data-collection drive, seconds of sim time"),
        DeclareLaunchArgument("seed", default_value="0", description="drive waypoint seed"),
        DeclareLaunchArgument("rtf", default_value="1.0", description="Gazebo real-time factor"),
        DeclareLaunchArgument("ped_start_topic", default_value="",
                              description="peds wait for std_msgs/Empty here (empty: walk at once)"),
        DeclareLaunchArgument("ped_seed", default_value="0",
                              description="> 0: random per-ped start delays (closed-loop episodes)"),
        DeclareLaunchArgument("ped_motion", default_value="straight",
                              description="straight | irregular (stop, turn and change speed at random)"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", gz_dir),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", world], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": os.path.join(gz_dir, "bridge.yaml")}, sim]),
        # camera optical frame: z forward, x right, y down
        Node(package="tf2_ros", executable="static_transform_publisher", parameters=[sim],
             arguments=["--x", "0.2", "--z", "0.55", "--qw", "0.5", "--qx", "-0.5", "--qy", "0.5",
                        "--qz", "-0.5", "--frame-id", "base_link", "--child-frame-id", "camera_optical"]),
        Node(package="tf2_ros", executable="static_transform_publisher", parameters=[sim],
             arguments=["--z", "0.65", "--frame-id", "base_link", "--child-frame-id", "lidar"]),
        ExecuteProcess(cmd=[sys.executable, os.path.join(share, "scripts", "gz_ped_mover.py"),
                            os.path.join(gz_dir, "wm_crossing_peds.json"),
                            "--ros-args", "-p", "use_sim_time:=true",
                            "-p", ["seed:=", LaunchConfiguration("ped_seed")],
                            "-p", ["motion:=", LaunchConfiguration("ped_motion")],
                            # quoted: rcl rejects an empty value
                            "-p", ["start_topic:='", LaunchConfiguration("ped_start_topic"), "'"]], output="screen"),
        OpaqueFunction(function=_optional, kwargs={"share": share}),
    ])
