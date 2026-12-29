// Latency of the camera -> future occupancy path on this machine (the head
// runs on one thread).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include "world_model_cpp/predictor.hpp"

int main(int argc, char ** argv)
{
  if (argc < 2) {
    std::printf("usage: world_model_cpp_bench HEAD.npz [frames=200] [width=640] [height=480]"
      " [ENCODER.gguf [threads=4]]\n");
    return 2;
  }
  const int frames = argc > 2 ? std::max(1, std::atoi(argv[2])) : 200;
  const int width = argc > 3 ? std::max(1, std::atoi(argv[3])) : 640;
  const int height = argc > 4 ? std::max(1, std::atoi(argv[4])) : 480;
  try {
    auto encoder = argc > 5 ?
      world_model::make_jepa_encoder(argv[5], argc > 6 ? std::atoi(argv[6]) : 4) :
      std::make_unique<world_model::PixelEncoder>(64);
    world_model::OccupancyPredictor predictor(
      std::move(encoder), world_model::OccupancyHead::load(argv[1]));
    const auto & head = predictor.head();
    std::printf("grid %dx%d, horizon %d, %zu earlier frame(s), image %dx%d\n",
      head.rows(), head.cols(), head.horizon(), head.prev_offsets().size(), width, height);

    std::vector<std::uint8_t> image(static_cast<std::size_t>(width) * height * 3);
    std::vector<double> ms;
    const std::vector<float> ego(16, 0.1F);
    for (int t = -5; t < frames; ++t) {        // the first few fill the history
      for (std::size_t i = 0; i < image.size(); ++i) {
        image[i] = static_cast<std::uint8_t>((i * 7 + static_cast<std::size_t>(t + 5) * 13) & 0xff);
      }
      const auto start = std::chrono::steady_clock::now();
      predictor.predict({image.data(), height, width, 3, 0, false}, ego);
      const std::chrono::duration<double, std::milli> d = std::chrono::steady_clock::now() - start;
      if (t >= 0) {
        ms.push_back(d.count());
      }
    }
    std::sort(ms.begin(), ms.end());
    std::printf("latency ms: p50 %.2f  p95 %.2f  max %.2f\n",
      ms[ms.size() / 2], ms[ms.size() * 95 / 100], ms.back());
  } catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
