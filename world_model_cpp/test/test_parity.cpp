// Compares C++ inference with the values make_fixtures.py got from world_model_py.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "world_model_cpp/lidar_forecast.hpp"
#include "world_model_cpp/npz.hpp"
#include "world_model_cpp/predictor.hpp"

namespace fs = std::filesystem;
using world_model::at;

namespace
{

int failures = 0;

void check(bool ok, const std::string & what)
{
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

double max_diff(const std::vector<float> & a, const float * b)
{
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - b[i]);
    worst = d <= worst ? worst : d;              // keeps a NaN difference
  }
  return worst;
}

// The same picture as padded BGRA must give the same features as packed RGB.
void run_layouts(world_model::Encoder & encoder)
{
  const int h = 37, w = 50;
  const std::size_t stride = w * 4 + 12;
  std::vector<std::uint8_t> rgb(h * w * 3), bgra(h * stride, 0xee);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      for (int k = 0; k < 3; ++k) {
        const auto v = static_cast<std::uint8_t>(r * 31 + c * 17 + k * 101);
        rgb[(r * w + c) * 3 + k] = v;
        bgra[r * stride + c * 4 + (2 - k)] = v;
      }
    }
  }
  check(encoder.encode({rgb.data(), h, w, 3, 0, false}).data ==
    encoder.encode({bgra.data(), h, w, 4, stride, true}).data, "BGRA layout differs");
}

void run_case(const std::string & stem)
{
  const auto z = world_model::load_npz(stem + ".case.npz");
  const auto frames = at(z, "frames").as<std::uint8_t>();
  const auto shape = at(z, "frames").shape;
  const auto egos = at(z, "egos").as<float>();
  const auto maps = at(z, "maps").as<float>();
  const auto proba = at(z, "proba").as<float>();
  const auto grids = at(z, "grids").as<std::int8_t>();
  const int size = at(z, "size").item<int>();
  const std::size_t n = shape[0], ego_n = egos.size() / n;
  const std::size_t frame_n = frames.size() / n, map_n = maps.size() / n, out_n = proba.size() / n;
  const int channels = shape.size() == 4 ? static_cast<int>(shape[3]) : 1;

  const auto weights = at(z, "weights").as<std::uint8_t>();
  const std::string gguf(weights.begin(), weights.end());
  const auto make_encoder = [&]() -> std::unique_ptr<world_model::Encoder> {
      if (gguf.empty()) {
        return std::make_unique<world_model::PixelEncoder>(size);
      }
      return world_model::make_jepa_encoder(gguf, 2);
    };

  auto head = world_model::OccupancyHead::load(stem + ".head.npz");
  const auto encoder = make_encoder();
  world_model::OccupancyPredictor predictor(make_encoder(), head);

  if (!gguf.empty()) {
    run_layouts(*encoder);
  }

  double map_diff = 0.0, proba_diff = 0.0;
  std::size_t off_by_one = 0, wrong = 0;
  std::vector<world_model::OccupancyHead::Lifted> lifted;
  for (std::size_t t = 0; t < n; ++t) {
    const world_model::ImageView image{frames.data() + t * frame_n, static_cast<int>(shape[1]),
      static_cast<int>(shape[2]), channels, 0, false};
    const std::vector<float> ego(egos.begin() + t * ego_n, egos.begin() + (t + 1) * ego_n);

    const auto map = encoder->encode(image);
    check(map.data.size() == map_n, stem + ": feature map size");
    map_diff = std::max(map_diff, max_diff(map.data, maps.data() + t * map_n));

    lifted.push_back(head.lift(map));
    std::vector<const world_model::OccupancyHead::Lifted *> earlier;
    for (const int offset : head.prev_offsets()) {
      if (t > 0) {
        earlier.push_back(&lifted[t - std::min<std::size_t>(offset, t)]);
      }
    }
    const auto p = head.predict_proba(lifted[t], earlier, ego);
    check(p.size() == out_n, stem + ": output size");
    const double d = max_diff(p, proba.data() + t * out_n);
    check(std::isfinite(d), stem + ": non-finite output");
    proba_diff = std::max(proba_diff, d);

    const auto g = predictor.predict(image, ego);
    check(g.size() == out_n, stem + ": grid size");
    for (std::size_t i = 0; i < g.size(); ++i) {
      const int want = grids[t * out_n + i];
      const int diff = std::abs(g[i] - want);
      off_by_one += diff == 1 && want >= 0 && g[i] >= 0;
      wrong += diff > 1 || (diff == 1 && (want < 0 || g[i] < 0));
    }
  }
  std::printf("%-16s map %.1e  proba %.1e  grid cells off by one %zu / %zu, worse %zu\n",
    fs::path(stem).filename().c_str(), map_diff, proba_diff, off_by_one, grids.size(), wrong);
  const double tol = at(z, "tol").item<double>();
  check(map_diff < (gguf.empty() ? 1e-6 : tol), stem + ": feature map differs");
  check(proba_diff < tol, stem + ": probabilities differ");
  // a value that lands on x.5 may round either way, more of them the looser tol is
  check(wrong == 0 && off_by_one * 1000 <= grids.size() * std::max(1.0, tol / 1e-4), stem + ": grids differ");
}

void run_ground(const std::string & path)
{
  const auto z = world_model::load_npz(path);
  const auto xyz = at(z, "points").as<double>();
  const auto want = at(z, "ground").as<double>();
  std::vector<world_model::Point3> points(want.size());
  for (std::size_t i = 0; i < xyz.size(); ++i) {points[i / 3][i % 3] = xyz[i];}
  const auto got = world_model::ground_height(points, 0.15);
  double worst = got.size() == want.size() ? 0.0 : 1e9;
  for (std::size_t i = 0; i < want.size() && worst < 1e9; ++i) {
    worst = std::max(worst, std::abs(got[i] - want[i]));
  }
  std::printf("%-16s %zu points, %.1e m\n", "ground", want.size(), worst);
  check(!want.empty() && worst < 1e-9, "ground height differs");
  check(world_model::ground_height({}).empty(), "ground of nothing");
}

template<typename F>
bool throws(F && f)
{
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

// A damaged weights file must be reported, never read out of bounds.
void run_damaged(const std::string & stem, const fs::path & dir)
{
  std::ifstream in(stem + ".head.npz", std::ios::binary);
  const std::string good((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string path = (dir / "damaged.npz").string();
  const auto rejected = [&path](const std::string & bytes) {
      std::ofstream(path, std::ios::binary) << bytes;
      return throws([&path] {world_model::OccupancyHead::load(path);});
    };
  check(throws([] {world_model::OccupancyHead::load("/nonexistent.npz");}), "missing file accepted");
  for (std::size_t n = 0; n < good.size(); n += 1 + good.size() / 97) {
    check(rejected(good.substr(0, n)), "truncated file accepted");
  }
  for (std::size_t i = 60; i < good.size() / 2; i += 1 + good.size() / 97) {
    std::string bad = good;
    bad[i] = static_cast<char>(bad[i] ^ 0x55);
    try {                                        // header padding may survive a flip
      std::ofstream(path, std::ios::binary) << bad;
      world_model::OccupancyHead::load(path);
    } catch (const std::exception &) {
    }
  }
  fs::remove(path);
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 2) {
    std::printf("usage: test_parity FIXTURE_DIR\n");
    return 2;
  }
  world_model::PixelEncoder pixels(16);
  run_layouts(pixels);
  check(throws([] {world_model::make_jepa_encoder("/nonexistent.gguf");}), "missing .gguf accepted");
  run_ground((fs::path(argv[1]) / "ground.npz").string());
  int cases = 0;
  std::string last;
  const std::string suffix = ".case.npz";
  for (const auto & e : fs::directory_iterator(argv[1])) {
    const std::string p = e.path().string();
    if (p.size() > suffix.size() && p.compare(p.size() - suffix.size(), suffix.size(), suffix) == 0) {
      last = p.substr(0, p.size() - suffix.size());
      run_case(last);
      ++cases;
    }
  }
  check(cases > 0, "no fixtures found");
  if (cases > 0) {
    run_damaged(last, argv[1]);
  }
  return failures ? 1 : 0;
}
