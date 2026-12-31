#include "world_model_cpp/lidar_forecast.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace world_model
{
namespace
{

void require(bool ok, const char * what)
{
  if (!ok) {
    throw std::invalid_argument(std::string("LiDAR forecast: ") + what);
  }
}

// square map of n x n cells with the lower corner at (x0, y0)
struct Map
{
  int n;
  double x0, y0, cell;
  std::vector<std::uint8_t> hit;

  Map(int size, double x, double y, double c)
  : n(size), x0(x), y0(y), cell(c), hit(static_cast<std::size_t>(size) * size) {}

  int index(const Point2 & p) const            // -1 outside
  {
    const double i = std::floor((p[0] - x0) / cell), j = std::floor((p[1] - y0) / cell);
    return i >= 0 && j >= 0 && i < n && j < n ? static_cast<int>(j) * n + static_cast<int>(i) : -1;
  }
  bool at(int i, int j) const
  {
    return i >= 0 && j >= 0 && i < n && j < n && hit[static_cast<std::size_t>(j) * n + i];
  }
};

// one way an obstacle may have moved after some time
struct Option
{
  double dx, dy, weight;
};

// Where an obstacle may be after `time`: it goes on at (vx, vy), or changes once on the
// way, at any time, and goes on from there. `speed`: of a standing one that sets off.
std::vector<Option> options(double vx, double vy, double speed, double rate, double time)
{
  struct Turn {double angle, scale, weight;};
  static constexpr double kEighth = 0.78539816339744831;
  static const std::vector<Turn> kWalking = {{0.0, 0.0, 0.3}, {kEighth, 1.0, 0.2},
    {-kEighth, 1.0, 0.2}, {2 * kEighth, 1.0, 0.1}, {-2 * kEighth, 1.0, 0.1},
    {4 * kEighth, 1.0, 0.1}};
  static const std::vector<Turn> kStanding = [] {
      std::vector<Turn> all;
      for (int k = 0; k < 8; ++k) {all.push_back({k * kEighth, 1.0, 0.125});}
      return all;
    }();
  constexpr int kTimes = 4;
  const double same = std::exp(-rate * time);
  std::vector<Option> out{{vx * time, vy * time, same}};
  const bool standing = vx == 0.0 && vy == 0.0;
  for (int k = 0; k < kTimes; ++k) {
    // equally likely moments of the change
    const double at = -std::log(1.0 - (1.0 - same) * (k + 0.5) / kTimes) / rate;
    for (const Turn & turn : standing ? kStanding : kWalking) {
      const double c = std::cos(turn.angle) * turn.scale, s = std::sin(turn.angle) * turn.scale;
      const double ax = standing ? speed : vx, ay = standing ? 0.0 : vy;
      out.push_back({vx * at + (c * ax - s * ay) * (time - at),
          vy * at + (s * ax + c * ay) * (time - at), (1.0 - same) * turn.weight / kTimes});
    }
  }
  return out;
}

}  // namespace

std::vector<double> ground_height(const std::vector<Point3> & points, double max_slope)
{
  constexpr double kCell = 1.0, kPercentile = 0.1, kOutlier = 0.5;
  constexpr int kWindow = 2;
  constexpr double kNone = std::numeric_limits<double>::infinity();
  if (points.empty()) {
    return {};
  }
  double lo_x = kNone, lo_y = kNone, hi_x = -kNone, hi_y = -kNone;
  for (const auto & p : points) {
    require(std::isfinite(p[0] + p[1] + p[2]), "points must be finite");
    lo_x = std::min(lo_x, std::floor(p[0] / kCell));
    lo_y = std::min(lo_y, std::floor(p[1] / kCell));
    hi_x = std::max(hi_x, std::floor(p[0] / kCell));
    hi_y = std::max(hi_y, std::floor(p[1] / kCell));
  }
  require(hi_x - lo_x < 4000.0 && hi_y - lo_y < 4000.0, "points are too far apart");
  const int w = static_cast<int>(hi_x - lo_x) + 1, h = static_cast<int>(hi_y - lo_y) + 1;
  std::vector<std::vector<double>> column(static_cast<std::size_t>(w) * h);
  std::vector<int> cell_of(points.size());
  for (std::size_t k = 0; k < points.size(); ++k) {
    cell_of[k] = static_cast<int>(std::floor(points[k][1] / kCell) - lo_y) * w +
      static_cast<int>(std::floor(points[k][0] / kCell) - lo_x);
    column[cell_of[k]].push_back(points[k][2]);
  }
  // a low percentile, not the minimum: LiDARs have stray returns below the ground
  std::vector<double> low(column.size(), kNone);
  for (std::size_t c = 0; c < column.size(); ++c) {
    if (auto & z = column[c]; !z.empty()) {
      const auto pick = z.begin() + static_cast<std::ptrdiff_t>((z.size() - 1) * kPercentile);
      std::nth_element(z.begin(), pick, z.end());
      low[c] = *pick;
    }
  }
  const auto around = [w, h](const std::vector<double> & v, int c, auto && use) {
      const int i = c % w, j = c / w;
      for (int dj = -kWindow; dj <= kWindow; ++dj) {
        for (int di = -kWindow; di <= kWindow; ++di) {
          if (i + di >= 0 && j + dj >= 0 && i + di < w && j + dj < h) {
            const double z = v[static_cast<std::size_t>(j + dj) * w + i + di];
            if (z < kNone) {use(z, std::hypot(di, dj));}
          }
        }
      }
    };
  // a column far below its neighbours is a stray return as well
  std::vector<double> kept = low, near;
  for (std::size_t c = 0; c < low.size(); ++c) {
    if (!(low[c] < kNone)) {continue;}
    near.clear();
    around(low, static_cast<int>(c), [&near](double z, double) {near.push_back(z);});
    std::sort(near.begin(), near.end());
    const std::size_t m = near.size() / 2;
    const double median = near.size() % 2 ? near[m] : 0.5 * (near[m - 1] + near[m]);
    if (low[c] < median - kOutlier) {kept[c] = kNone;}
  }
  std::vector<double> ground(low.size(), kNone);
  for (std::size_t c = 0; c < low.size(); ++c) {
    if (!(low[c] < kNone)) {continue;}
    around(kept, static_cast<int>(c), [&](double z, double steps) {
        ground[c] = std::min(ground[c], z + max_slope * kCell * steps);
      });
  }
  std::vector<double> out(points.size());
  for (std::size_t k = 0; k < points.size(); ++k) {out[k] = ground[cell_of[k]];}
  return out;
}

LidarForecaster::LidarForecaster(const LidarForecastParams & params)
: p_(params)
{
  const auto positive = [](double v) {return std::isfinite(v) && v > 0.0;};
  require(p_.rows > 0 && p_.cols > 0 && p_.rows <= 2000 && p_.cols <= 2000,
    "rows and cols must be between 1 and 2000");
  require(p_.horizon > 0 && p_.horizon <= 100, "horizon must be between 1 and 100");
  require(positive(p_.resolution) && positive(p_.dt) && positive(p_.compare_after) &&
    positive(p_.window) && positive(p_.cell) && positive(p_.max_speed) && positive(p_.max_size),
    "sizes, times and speeds must be positive");
  require(std::isfinite(p_.origin_x) && std::isfinite(p_.origin_y), "the origin must be finite");
  require(p_.change_rate >= 0.0 && std::isfinite(p_.change_rate) && p_.remember >= 0.0 &&
    std::isfinite(p_.remember), "change_rate and remember must not be negative");
  require(p_.window <= p_.compare_after, "window must not be longer than compare_after");
  window_ns_ = std::llround(p_.window * 1e9);
  compare_ns_ = std::llround(p_.compare_after * 1e9);
  const double reach = std::round(p_.max_speed * p_.compare_after / p_.cell);
  require(reach >= 1.0 && reach <= 100.0, "max_speed * compare_after must be 1 to 100 cells");
  reach_ = static_cast<int>(reach);
  radius_ = 0.0;
  for (const double cx : {p_.origin_x, p_.origin_x + p_.cols * p_.resolution}) {
    for (const double cy : {p_.origin_y, p_.origin_y + p_.rows * p_.resolution}) {
      radius_ = std::max(radius_, std::hypot(cx, cy));
    }
  }
  radius_ += p_.max_speed * p_.horizon * p_.dt;
  require(radius_ / p_.cell <= 4000.0, "the grid is too large for this cell size");
}

void LidarForecaster::add_scan(std::int64_t stamp_ns, std::vector<Point2> points)
{
  if (!scans_.empty() && stamp_ns < scans_.back().stamp) {
    scans_.clear();
    movers_.clear();
  }
  scans_.push_back({stamp_ns, std::move(points)});
  while (scans_.front().stamp <= stamp_ns - compare_ns_ - window_ns_) {
    scans_.pop_front();
  }
}

std::vector<Point2> LidarForecaster::points_until(std::int64_t stamp) const
{
  std::vector<Point2> out;
  for (const auto & s : scans_) {
    if (s.stamp > stamp - window_ns_ && s.stamp <= stamp) {
      out.insert(out.end(), s.points.begin(), s.points.end());
    }
  }
  return out;
}

std::vector<std::int8_t> LidarForecaster::predict(double x, double y, double yaw)
{
  const std::size_t cells = static_cast<std::size_t>(p_.rows) * p_.cols;
  std::vector<std::int8_t> out(cells * p_.horizon, 0);
  moving_ = 0;
  if (scans_.empty()) {
    return out;
  }
  const auto now = points_until(scans_.back().stamp);
  const auto before = points_until(scans_.back().stamp - compare_ns_);

  // Both maps have the axes of the fixed frame and the same cell borders at every
  // call. They reach far enough for obstacles that will enter the grid.
  const double half = std::ceil(radius_ / p_.cell);
  const int n = 2 * static_cast<int>(half) + 1;
  const double x0 = (std::floor(x / p_.cell) - half) * p_.cell;
  const double y0 = (std::floor(y / p_.cell) - half) * p_.cell;
  Map a(n, x0, y0, p_.cell), b(n, x0, y0, p_.cell);
  std::vector<int> cell_of(now.size());
  for (std::size_t k = 0; k < now.size(); ++k) {
    cell_of[k] = a.index(now[k]);
    if (cell_of[k] >= 0) {a.hit[cell_of[k]] = 1;}
  }
  for (const auto & p : before) {
    const int c = b.index(p);
    if (c >= 0) {b.hit[c] = 1;}
  }
  // earlier map as a score: 1 on a hit, 0.5 next to one
  std::vector<float> score(b.hit.size(), 0.0F);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (!b.at(i, j)) {continue;}
      for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
          if (i + di < 0 || j + dj < 0 || i + di >= n || j + dj >= n) {continue;}
          float & s = score[static_cast<std::size_t>(j + dj) * n + i + di];
          s = std::max(s, di == 0 && dj == 0 ? 1.0F : 0.5F);
        }
      }
    }
  }

  // Obstacles: hits at most two cells apart belong together.
  std::vector<int> label(a.hit.size(), -1);
  std::vector<Point2> velocity;
  std::vector<int> member;
  const std::int64_t stamp = scans_.back().stamp;
  struct Uncertain                             // an obstacle that may change its motion
  {
    int id;
    double speed;
    std::vector<int> cells;
  };
  std::vector<Uncertain> uncertain;
  std::vector<Mover> movers;
  for (int start = 0; start < n * n; ++start) {
    if (!a.hit[start] || label[start] >= 0) {continue;}
    const int id = static_cast<int>(velocity.size());
    velocity.push_back({0.0, 0.0});
    member.assign(1, start);
    label[start] = id;
    int lo_i = n, hi_i = -1, lo_j = n, hi_j = -1;
    for (std::size_t m = 0; m < member.size(); ++m) {
      const int i = member[m] % n, j = member[m] / n;
      lo_i = std::min(lo_i, i);
      hi_i = std::max(hi_i, i);
      lo_j = std::min(lo_j, j);
      hi_j = std::max(hi_j, j);
      for (int dj = -2; dj <= 2; ++dj) {
        for (int di = -2; di <= 2; ++di) {
          if (!a.at(i + di, j + dj)) {continue;}
          const int c = (j + dj) * n + i + di;
          if (label[c] < 0) {
            label[c] = id;
            member.push_back(c);
          }
        }
      }
    }
    if (member.size() < 3 || std::max(hi_i - lo_i, hi_j - lo_j) * p_.cell > p_.max_size) {
      continue;
    }
    // where was it before? The shift with the best overlap, slower ones first.
    double best = -1.0, still = 0.0;
    int best_i = 0, best_j = 0;
    for (int sj = -reach_; sj <= reach_; ++sj) {
      for (int si = -reach_; si <= reach_; ++si) {
        if (si * si + sj * sj > reach_ * reach_) {continue;}
        double sum = 0.0;
        for (const int c : member) {
          const int i = c % n - si, j = c / n - sj;
          if (i >= 0 && j >= 0 && i < n && j < n) {
            sum += score[static_cast<std::size_t>(j) * n + i];
          }
        }
        const double value = sum / member.size() - 0.16 * std::hypot(si, sj) / reach_;
        if (si == 0 && sj == 0) {still = value;}
        if (value > best) {
          best = value;
          best_i = si;
          best_j = sj;
        }
      }
    }
    // clearly better than standing still, or it stands still
    if (best > still + 0.15 && best > 0.4) {
      velocity[id] = {best_i * p_.cell / p_.compare_after, best_j * p_.cell / p_.compare_after};
      ++moving_;
    }
    if (p_.change_rate > 0.0) {
      Point2 at{0.0, 0.0};
      for (const int c : member) {
        at[0] += (x0 + (c % n + 0.5) * p_.cell) / member.size();
        at[1] += (y0 + (c / n + 0.5) * p_.cell) / member.size();
      }
      // the nearest one from before within reach is the same obstacle
      auto same = movers_.end();
      double nearest = 0.0;
      for (auto m = movers_.begin(); m != movers_.end(); ++m) {
        const double far = std::hypot(m->at[0] - at[0], m->at[1] - at[1]);
        if (far <= 0.4 + m->speed * (stamp - m->seen) * 1e-9 && (same == movers_.end() || far < nearest)) {
          same = m;
          nearest = far;
        }
      }
      double speed = std::hypot(velocity[id][0], velocity[id][1]);
      if (speed > 0.0) {
        if (same != movers_.end()) {
          // its usual speed, over about 2 s: just before a stop the measured one drops
          speed += (same->speed - speed) * std::exp(-(stamp - same->seen) * 1e-9 / 2.0);
        }
        movers.push_back({at, speed, stamp, stamp});
      } else if (same != movers_.end()) {
        speed = same->speed;
        movers.push_back({at, speed, same->moved, stamp});
      }
      if (same != movers_.end()) {movers_.erase(same);}
      if (speed > 0.0) {uncertain.push_back({id, speed, member});}
    }
  }
  // keep those that are hidden for a moment
  for (const auto & m : movers_) {
    if (stamp - m.seen < 1000000000) {movers.push_back(m);}
  }
  movers_.clear();
  for (const auto & m : movers) {
    if (stamp - m.moved <= p_.remember * 1e9) {movers_.push_back(m);}
  }

  const double c = std::cos(yaw), s = std::sin(yaw);
  const auto grid_cell = [&](double px, double py) {       // -1 outside
      const double dx = px - x, dy = py - y;
      const double col = std::floor((c * dx + s * dy - p_.origin_x) / p_.resolution);
      const double row = std::floor((-s * dx + c * dy - p_.origin_y) / p_.resolution);
      return col >= 0 && row >= 0 && col < p_.cols && row < p_.rows ?
             static_cast<int>(row) * p_.cols + static_cast<int>(col) : -1;
    };
  std::vector<std::uint8_t> is_uncertain(velocity.size(), 0);
  if (!uncertain.empty()) {
    std::vector<std::vector<Point2>> points(velocity.size());
    for (const auto & u : uncertain) {is_uncertain[u.id] = 1;}
    for (std::size_t k = 0; k < now.size(); ++k) {
      if (cell_of[k] >= 0 && is_uncertain[label[cell_of[k]]]) {
        points[label[cell_of[k]]].push_back(now[k]);
      }
    }
    std::vector<float> free(cells), hit(cells);            // free: chance that nobody is there
    std::vector<int> last(cells), touched;
    std::vector<Point2> centres;
    for (int t = 0; t < p_.horizon; ++t) {
      std::fill(free.begin(), free.end(), 1.0F);
      std::fill(last.begin(), last.end(), -1);
      int serial = 0;
      for (const auto & u : uncertain) {
        const Point2 & v = velocity[u.id];
        centres.clear();
        for (const int m : u.cells) {
          centres.push_back({x0 + (m % n + 0.5) * p_.cell, y0 + (m / n + 0.5) * p_.cell});
        }
        touched.clear();
        const auto ways = options(v[0], v[1], u.speed, p_.change_rate, (t + 1) * p_.dt);
        for (std::size_t w = 0; w < ways.size(); ++w, ++serial) {
          for (const Point2 & q : w == 0 ? points[u.id] : centres) {
            const int g = grid_cell(q[0] + ways[w].dx, q[1] + ways[w].dy);
            if (g < 0 || last[g] == serial) {continue;}
            last[g] = serial;
            if (hit[g] == 0.0F) {touched.push_back(g);}
            hit[g] += static_cast<float>(ways[w].weight);
          }
        }
        for (const int g : touched) {
          free[g] *= 1.0F - std::min(hit[g], 1.0F);
          hit[g] = 0.0F;
        }
      }
      for (std::size_t g = 0; g < cells; ++g) {
        out[t * cells + g] = static_cast<std::int8_t>(std::lround(100.0F * (1.0F - free[g])));
      }
    }
  }
  for (std::size_t k = 0; k < now.size(); ++k) {
    if (cell_of[k] < 0 || is_uncertain[label[cell_of[k]]]) {continue;}
    const Point2 & v = velocity[label[cell_of[k]]];
    for (int t = 0; t < p_.horizon; ++t) {
      const double time = (t + 1) * p_.dt;
      const int g = grid_cell(now[k][0] + v[0] * time, now[k][1] + v[1] * time);
      if (g >= 0) {out[t * cells + g] = 100;}
    }
  }
  return out;
}

}  // namespace world_model
