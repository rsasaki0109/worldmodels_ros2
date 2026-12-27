# world_model_cpp

C++ inference for the camera → future occupancy path of `world_model_py`: the
`pixels` encoder, the occupancy head and its frame history. It loads the same
`.npz` heads and needs only zlib: no Python, PyTorch or ROS at run time.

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

Heads trained on `ijepa` / `vjepa2` load too, but no JEPA backbone is included.
To run one, implement `world_model::Encoder`.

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

## Latency

640×480 image, `pixels` encoder, one thread, x86-64 with AVX2 (Xeon, 2.1 GHz),
median in ms. ROS message handling is not included.

| head | C++ | Python (numpy) |
|---|---|---|
| 16×16 grid, 8 steps, 2 earlier frames | 2.0 | 8.5 |
| 48×48 grid, 15 steps, 3 earlier frames | 22.6 | 69.0 |

Measure yours with `build/world_model_cpp_bench my_head.npz`. ARM is untested.
