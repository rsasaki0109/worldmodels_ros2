import os
from glob import glob

from setuptools import find_packages, setup

package_name = "world_model_viz"

setup(
    name=package_name,
    version="0.7.3",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
        (os.path.join("share", package_name, "foxglove"), glob("foxglove/*.json")),
        (os.path.join("share", package_name, "demo"), ["demo/occupancy_head_gz.npz"]),
        (os.path.join("share", package_name, "demo", "gz_crossing"), glob("demo/gz_crossing/*")),
        (os.path.join("share", package_name, "demo", "gz_walkers"), glob("demo/gz_walkers/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Ryohei Sasaki",
    maintainer_email="rsasaki0109@gmail.com",
    description="RViz/Foxglove visualization of imagined World Model futures.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "occupancy_marker_node = world_model_viz.occupancy_marker_node:main",
            "bag_adapter_node = world_model_viz.bag_adapter_node:main",
            "bag_tf_node = world_model_viz.bag_tf_node:main",
            "counterfactual_marker_node = world_model_viz.counterfactual_marker_node:main",
            "costmap_preview_node = world_model_viz.costmap_preview_node:main",
        ],
    },
)
