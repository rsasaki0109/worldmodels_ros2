// Occupancy forecast from LiDAR alone: no training, no weights, no camera.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace world_model
{

struct LidarForecastParams
{
  // output grid, in the robot frame; (origin_x, origin_y) is its lower corner
  int rows = 48;                   // cells along y
  int cols = 48;                   // cells along x
  double resolution = 0.25;        // m
  double origin_x = -6.0;
  double origin_y = -6.0;
  int horizon = 4;
  double dt = 0.5;                 // s per step
  // motion estimate
  double compare_after = 0.5;      // s between the two maps that are compared
  double window = 0.2;             // s of scans in each map
  double cell = 0.125;             // m, cell of these maps
  double max_speed = 2.0;          // m/s
  double max_size = 2.0;           // m; anything larger counts as standing still
};

using Point2 = std::array<double, 2>;
using Point3 = std::array<double, 3>;

/// Height of the ground under each point (z along gravity), estimated from the lowest
/// points around it, so slopes and a walking robot's pitch do no harm. Same as
/// world_model_py's height_above_ground with its default cell, window, percentile and
/// outlier. `max_slope`: steepest ground, rise over run. Points must be finite.
std::vector<double> ground_height(const std::vector<Point3> & points, double max_slope = 0.15);

/// Finds how each small obstacle moved over the last `compare_after` seconds and
/// lets it go on at that velocity. Not thread-safe.
class LidarForecaster
{
public:
  /// Throws std::invalid_argument on values that make no sense.
  explicit LidarForecaster(const LidarForecastParams & params);

  /// Obstacle points (ground removed) in a frame that does not move with the
  /// robot, such as odom. A stamp before the last one forgets everything.
  void add_scan(std::int64_t stamp_ns, std::vector<Point2> points);

  /// Forecast from the newest scan. (x, y, yaw): the robot in the fixed frame at
  /// that time. Returns (horizon, rows, cols) values, 100 = occupied, 0 = not.
  /// Until `compare_after` seconds of scans are in, everything stands still.
  std::vector<std::int8_t> predict(double x, double y, double yaw);

  /// Obstacles seen as moving in the last predict().
  int moving() const {return moving_;}
  /// Points farther than this from the robot (m) cannot change the forecast.
  double reach() const {return radius_;}
  const LidarForecastParams & params() const {return p_;}

private:
  struct Scan
  {
    std::int64_t stamp;
    std::vector<Point2> points;
  };
  std::vector<Point2> points_until(std::int64_t stamp) const;

  LidarForecastParams p_;
  std::int64_t window_ns_, compare_ns_;
  std::deque<Scan> scans_;
  double radius_;
  int reach_;                                  // max_speed * compare_after, in cells
  int moving_ = 0;
};

}  // namespace world_model
