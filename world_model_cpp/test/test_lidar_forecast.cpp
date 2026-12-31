// Made-up scenes with known motion.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "world_model_cpp/lidar_forecast.hpp"

using world_model::LidarForecaster;
using world_model::LidarForecastParams;
using world_model::Point2;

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

// a person: ring of points, 0.25 m radius
void person(std::vector<Point2> & out, double x, double y)
{
  for (int k = 0; k < 40; ++k) {
    out.push_back({x + 0.25 * std::cos(k * 0.157), y + 0.25 * std::sin(k * 0.157)});
  }
}

void wall(std::vector<Point2> & out, double x)
{
  for (double y = -5.0; y < 5.0; y += 0.05) {out.push_back({x, y});}
}

// centre of the occupied cells near (x, y) in step t, robot frame
struct Blob {double x = 0.0, y = 0.0; int cells = 0;};
Blob blob(
  const std::vector<std::int8_t> & g, const LidarForecastParams & p, int t, double x, double y,
  double r = 0.8)
{
  Blob b;
  for (int j = 0; j < p.rows; ++j) {
    for (int i = 0; i < p.cols; ++i) {
      const double cx = p.origin_x + (i + 0.5) * p.resolution;
      const double cy = p.origin_y + (j + 0.5) * p.resolution;
      if (g[(t * p.rows + j) * p.cols + i] == 100 && std::hypot(cx - x, cy - y) < r) {
        b.x += cx;
        b.y += cy;
        ++b.cells;
      }
    }
  }
  if (b.cells) {
    b.x /= b.cells;
    b.y /= b.cells;
  }
  return b;
}

template<typename F>
bool throws(F f)
{
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

constexpr std::int64_t kStep = 100000000;      // 10 Hz

}  // namespace

int main()
{
  const LidarForecastParams p;

  // The robot drives and turns; a person walks at (-0.6, 1.0) m/s, one stands, a wall.
  LidarForecaster f(p);
  std::vector<std::int8_t> g;
  double rx = 0.0, ry = 0.0, yaw = 0.0, t = 0.0;
  for (int k = 0; k <= 10; ++k) {
    t = k * 0.1;
    std::vector<Point2> pts;
    person(pts, 4.0 - 0.6 * t, -2.0 + 1.0 * t);
    person(pts, 2.0, 3.0);
    wall(pts, 5.5);
    f.add_scan(k * kStep, pts);
    rx = 0.5 * t;
    ry = 0.1 * t;
    yaw = 0.4 * t;
    g = f.predict(rx, ry, yaw);
    if (k == 0) {check(f.moving() == 0, "one scan: nothing moves");}
  }
  check(g.size() == 4u * 48 * 48, "size");
  check(f.moving() == 1, "one obstacle moves, not " + std::to_string(f.moving()));
  const auto robot = [&](double x, double y) {
      const double dx = x - rx, dy = y - ry;
      return Point2{std::cos(yaw) * dx + std::sin(yaw) * dy, -std::sin(yaw) * dx + std::cos(yaw) * dy};
    };
  for (int s = 0; s < p.horizon; ++s) {
    const double at = t + (s + 1) * p.dt;
    const auto w = robot(4.0 - 0.6 * at, -2.0 + 1.0 * at);
    const auto b = blob(g, p, s, w[0], w[1]);
    check(b.cells >= 4 && std::hypot(b.x - w[0], b.y - w[1]) < 0.35,
      "walking person, step " + std::to_string(s));
    const auto q = robot(2.0, 3.0);
    const auto still = blob(g, p, s, q[0], q[1], 0.6);
    check(still.cells >= 4 && std::hypot(still.x - q[0], still.y - q[1]) < 0.2,
      "standing person, step " + std::to_string(s));
    const auto m = robot(5.5, 0.0);
    check(blob(g, p, s, m[0], m[1], 0.3).cells > 0, "wall, step " + std::to_string(s));
  }
  const auto old = robot(4.0 - 0.6 * t, -2.0 + 1.0 * t);
  check(blob(g, p, 3, old[0], old[1], 0.4).cells == 0, "the walker has left after 2 s");

  // someone outside the grid walks into it
  LidarForecaster in(p);
  for (int k = 0; k <= 8; ++k) {
    std::vector<Point2> pts;
    person(pts, 7.5 - 1.0 * k * 0.1, 0.0);
    in.add_scan(k * kStep, pts);
  }
  g = in.predict(0.0, 0.0, 0.0);
  check(blob(g, p, 0, 6.2, 0.0, 0.3).cells == 0, "not in the grid yet");
  check(blob(g, p, 3, 4.7, 0.0, 0.5).cells >= 4, "enters the grid");

  // going back in time forgets the past, so nothing can be seen moving
  std::vector<Point2> pts;
  person(pts, 3.0, 0.0);
  in.add_scan(0, pts);
  g = in.predict(0.0, 0.0, 0.0);
  check(in.moving() == 0 && blob(g, p, 3, 3.0, 0.0, 0.5).cells >= 4, "restart");

  // with a change_rate: the likeliest future as before, and some chance elsewhere
  LidarForecastParams maybe;
  maybe.change_rate = 0.3;
  LidarForecaster u(maybe), sure(p);
  const auto scene = [&](double t0, double until) {        // walks, then stands
      for (int k = static_cast<int>(std::lround(t0 * 10)); k <= std::lround(until * 10); ++k) {
        std::vector<Point2> s;
        person(s, 3.0, -2.0 + std::min(k * 0.1, 2.0));
        person(s, -3.0, 0.0);                              // never moves
        u.add_scan(k * kStep, s);
        sure.add_scan(k * kStep, s);
        g = u.predict(0.0, 0.0, 0.0);
      }
      return sure.predict(0.0, 0.0, 0.0);
    };
  const auto value = [&](int step, double x, double y) {
      return static_cast<int>(g[(step * p.rows + static_cast<int>((y + 6.0) / p.resolution)) *
               p.cols + static_cast<int>((x + 6.0) / p.resolution)]);
    };
  auto one = scene(0.0, 1.0);                              // at (3, -1), 1 m/s along y
  bool same = true;
  for (std::size_t k = 0; k < g.size(); ++k) {same = same && (g[k] >= 50) == (one[k] == 100);}
  check(same, "above 50: the same cells as without change_rate");
  check(value(3, 3.0, 1.1) >= 54 && value(3, 3.0, 1.1) < 80, "goes on: about exp(-0.3 * 2)");
  check(value(3, 3.0, -1.0) > 0 && value(3, 3.0, -1.0) < 50, "may have stopped or turned back");
  check(value(3, 3.0, -4.0) == 0, "too far to get to");
  check(value(3, -3.0, 0.2) == 100 && value(3, -3.0, 0.9) == 0, "never moved: stays");
  scene(1.1, 4.0);                                         // stands at (3, 0) since 2 s
  check(u.moving() == 0, "it has stopped");
  check(value(3, 3.0, 0.2) >= 54 && value(3, 3.0, 0.9) > 0 && value(3, 2.1, 0.0) > 0,
    "it moved before: may set off");
  scene(4.1, 14.0);
  check(value(3, 3.0, 0.2) == 100 && value(3, 3.0, 0.9) == 0, "forgotten after 10 s");

  // empty input
  LidarForecaster none(p);
  check(none.predict(0.0, 0.0, 0.0) == std::vector<std::int8_t>(4 * 48 * 48, 0), "no scan");
  none.add_scan(0, {});
  check(none.predict(0.0, 0.0, 0.0) == std::vector<std::int8_t>(4 * 48 * 48, 0), "empty scan");

  for (double LidarForecastParams::* field : {&LidarForecastParams::resolution,
      &LidarForecastParams::dt, &LidarForecastParams::cell, &LidarForecastParams::max_speed})
  {
    for (const double v : {0.0, -1.0, std::nan("")}) {
      LidarForecastParams bad;
      bad.*field = v;
      check(throws([&] {LidarForecaster{bad};}), "bad value accepted");
    }
  }
  LidarForecastParams bad;
  bad.change_rate = -0.1;
  check(throws([&] {LidarForecaster{bad};}), "negative change_rate accepted");
  bad.change_rate = 0.0;
  bad.window = 1.0;
  check(throws([&] {LidarForecaster{bad};}), "window longer than compare_after accepted");

  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
