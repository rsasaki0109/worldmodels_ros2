# world_model_cpp

C++ inference for the camera → future occupancy path of `world_model_py`: the
`pixels` encoder or a JEPA, the occupancy head and its frame history. It loads
the same `.npz` heads and needs only zlib: no Python, PyTorch or ROS at run time.

It is a library. The ROS 2 node built on it is
[`world_model_runtime`](../world_model_runtime/README.md).

```cpp
#include "world_model_cpp/predictor.hpp"

world_model::OccupancyPredictor predictor(
  std::make_unique<world_model::PixelEncoder>(64),
  world_model::OccupancyHead::load("occupancy_head_pixels.npz"));

// once per frame -> (horizon, rows, cols) OccupancyGrid values, -1 = unknown
auto grids = predictor.predict({rgb, height, width, 3, 0, false}, {linear_x, angular_z});
```

`world_model_cpp/lidar_forecast.hpp` is separate from all this: `LidarForecaster`
predicts from LiDAR points alone, without weights ([how it works and how
good it is](../world_model_runtime/README.md#lidar_forecast_node)).

## JEPA encoders

Off by default. `-DWORLD_MODEL_CPP_JEPA=ON` downloads
[jepa.cpp](https://github.com/aselimc/jepa.cpp) (MIT) at a pinned version, links
it into the library, and enables `make_jepa_encoder`:

```bash
colcon build --packages-up-to world_model_runtime --cmake-args -DWORLD_MODEL_CPP_JEPA=ON
```
```cpp
auto encoder = world_model::make_jepa_encoder("lejepa-vits16-pretrain-in1k-f16.gguf", 4);  // threads
```

It is tested with LeJEPA ViT-S/16
([weights](https://huggingface.co/jepacpp/lejepa-vits16-pretrain-in1k-GGUF), 44 MB,
Apache-2.0). Other single-image models in jepa.cpp's format should load, but
check their licence: I-JEPA's weights are non-commercial.

Train the head on the same file, so that it sees the same features:

```bash
# in the virtual environment of docs/install.md
~/wm_venv/bin/pip install cpp-jepa
~/wm_venv/bin/python world_model_py/test/train_occupancy_head.py --encoder lejepa \
    --model-id lejepa-vits16-pretrain-in1k-f16.gguf --out occ_out
```

The build targets this machine's CPU. Add `-DJEPA_NATIVE=OFF` for a binary that
runs elsewhere. For any other backbone, implement `world_model::Encoder`.

## Build and test

```bash
colcon build --packages-select world_model_cpp      # in a ROS 2 workspace
# or without ROS:
cmake -S world_model_cpp -B build && cmake --build build && ctest --test-dir build
```

The test needs Python with numpy: it computes the expected values with
`world_model_py` on the spot, so the two implementations cannot drift apart.
To check your own head (64×64 `pixels` encoder):

```bash
python3 world_model_cpp/test/make_fixtures.py /tmp/parity my_head.npz
build/test_parity /tmp/parity
```

With `WORLD_MODEL_CPP_JEPA=ON` the test also needs `pip install cpp-jepa`, and
runs a tiny random ViT. On the real LeJEPA weights, C++ and Python give identical
features when both use the same jepa.cpp build. The pip wheel is compiled for a
generic CPU, and there f16 rounding moves features by up to 0.004.

## Latency

640×480 image, `pixels` encoder, one thread, x86-64 with AVX2 (Xeon, 2.1 GHz),
median in ms. ROS message handling is not included.

| head | C++ | Python (numpy) |
|---|---|---|
| 16×16 grid, 8 steps, 2 earlier frames | 2.0 | 8.5 |
| 48×48 grid, 15 steps, 3 earlier frames | 22.6 | 69.0 |

With LeJEPA ViT-S/16 (f16) on 1600×900 images and a 48×48 grid, 4 steps, 1
earlier frame, on the same kind of CPU:

| encoder threads | 1 | 2 | 4 | `pixels` (1 thread) |
|---|---|---|---|---|
| ms | 250 | 150 | 105 | 23 |

At 4 threads that is about 10 ms of preprocessing, 60 ms of encoder and 23 ms of
head, plus overhead.

Measure yours with `build/world_model_cpp_bench my_head.npz`, or
`... my_head.npz 200 640 480 weights.gguf 4` for a JEPA. ARM is untested.
