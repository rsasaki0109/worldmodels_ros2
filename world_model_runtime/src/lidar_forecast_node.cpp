// LiDAR points + TF -> FutureOccupancy: no camera, no trained weights.
//
// Publishes on the same topic as occupancy_node and world_model_py's
// runtime_node, so the Nav2 plugins read any of them.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "message_filters/subscriber.h"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "tf2/LinearMath/Transform.h"
#include "tf2/exceptions.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/create_timer_ros.h"
#include "tf2_ros/message_filter.h"
#include "tf2_ros/transform_listener.h"
#include "world_model_cpp/lidar_forecast.hpp"
#include "world_model_msgs/msg/future_occupancy.hpp"

namespace world_model_runtime
{
namespace
{

tf2::Transform to_tf(const geometry_msgs::msg::TransformStamped & msg)
{
  const auto & t = msg.transform.translation;
  const auto & q = msg.transform.rotation;
  return tf2::Transform(tf2::Quaternion(q.x, q.y, q.z, q.w), tf2::Vector3(t.x, t.y, t.z));
}

bool has_xyz(const sensor_msgs::msg::PointCloud2 & msg)
{
  int found = 0;
  for (const auto & f : msg.fields) {
    if (f.name == "x" || f.name == "y" || f.name == "z") {
      found += f.datatype == sensor_msgs::msg::PointField::FLOAT32 &&
        f.offset + 4 <= msg.point_step;
    }
  }
  return found == 3 && !msg.is_bigendian &&
         msg.data.size() >= std::size_t{msg.width} * msg.height * msg.point_step &&
         (msg.height <= 1 || msg.row_step == msg.width * msg.point_step);
}

}  // namespace

class LidarForecastNode : public rclcpp::Node
{
public:
  explicit LidarForecastNode(const rclcpp::NodeOptions & options)
  : Node("world_model_runtime", options)
  {
    world_model::LidarForecastParams p;
    frame_ = declare_parameter<std::string>("occupancy_frame", "base_link");
    fixed_frame_ = declare_parameter<std::string>("fixed_frame", "odom");
    p.rows = static_cast<int>(declare_parameter<int>("rows", p.rows));
    p.cols = static_cast<int>(declare_parameter<int>("cols", p.cols));
    p.resolution = declare_parameter<double>("resolution", p.resolution);
    p.origin_x = declare_parameter<double>("origin_x", p.origin_x);
    p.origin_y = declare_parameter<double>("origin_y", p.origin_y);
    p.horizon = static_cast<int>(declare_parameter<int>("horizon", p.horizon));
    p.dt = declare_parameter<double>("dt", p.dt);
    p.max_speed = declare_parameter<double>("max_speed", p.max_speed);
    p.max_size = declare_parameter<double>("max_size", p.max_size);
    p.change_rate = declare_parameter<double>("change_rate", p.change_rate);
    // points between these heights above the ground are obstacles
    min_height_ = declare_parameter<double>("min_obstacle_height", 0.3);
    max_height_ = declare_parameter<double>("max_obstacle_height", 2.0);
    // height of the ground under the robot in occupancy_frame (negative for a frame in
    // the body of a legged robot), and the steepest ground (rise over run)
    ground_height_ = declare_parameter<double>("ground_height", 0.0);
    max_slope_ = declare_parameter<double>("max_ground_slope", 0.15);
    // points closer than this to the centre of occupancy_frame are the robot itself
    min_range_ = declare_parameter<double>("min_range", 0.3);
    min_period_ns_ = static_cast<std::int64_t>(declare_parameter<double>("min_period", 0.0) * 1e9);
    if (!(min_height_ < max_height_)) {
      throw std::invalid_argument("min_obstacle_height must be below max_obstacle_height");
    }
    forecaster_ = std::make_unique<world_model::LidarForecaster>(p);

    pub_ = create_publisher<world_model_msgs::msg::FutureOccupancy>("~/future_occupancy", 10);
    buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    buffer_->setCreateTimerInterface(std::make_shared<tf2_ros::CreateTimerROS>(
      get_node_base_interface(), get_node_timers_interface()));
    listener_ = std::make_shared<tf2_ros::TransformListener>(*buffer_);
    sub_.subscribe(this, "points", rmw_qos_profile_sensor_data);
    // a scan waits here until TF at its stamp is known
    filter_ = std::make_shared<tf2_ros::MessageFilter<sensor_msgs::msg::PointCloud2>>(
      sub_, *buffer_, "", 5, get_node_logging_interface(), get_node_clock_interface(),
      std::chrono::milliseconds(500));
    filter_->setTargetFrames({fixed_frame_, frame_});
    filter_->registerCallback(&LidarForecastNode::on_points, this);
    sub_.registerCallback(
      std::function<void(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &)>(
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr & msg) {
          std::lock_guard<std::mutex> lock(mutex_);
          sensor_frame_ = msg->header.frame_id;
          ++waiting_;
        }));
    check_ = create_wall_timer(std::chrono::seconds(5), [this]() {
          std::lock_guard<std::mutex> lock(mutex_);
          if (waiting_ > 5) {
            RCLCPP_WARN(get_logger(),
              "scans arrive, but TF does not connect '%s' to '%s' and '%s' at their stamps",
              sensor_frame_.c_str(), frame_.c_str(), fixed_frame_.c_str());
          }
        });
    RCLCPP_INFO(get_logger(), "LiDAR forecast: %dx%d cells of %.2f m around '%s', %d steps of %.2f s",
      p.rows, p.cols, p.resolution, frame_.c_str(), p.horizon, p.dt);
  }

private:
  void on_points(const sensor_msgs::msg::PointCloud2::ConstSharedPtr & msg)
  {
    // the filter calls this from the subscription's or the TF listener's thread
    std::lock_guard<std::mutex> lock(mutex_);
    waiting_ = 0;
    if (!has_xyz(*msg)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "ignoring a point cloud without little-endian float32 x, y, z");
      return;
    }
    tf2::Transform sensor_to_base, base_to_fixed;
    try {
      const auto stamp = tf2_ros::fromMsg(msg->header.stamp);
      sensor_to_base = to_tf(buffer_->lookupTransform(frame_, msg->header.frame_id, stamp));
      base_to_fixed = to_tf(buffer_->lookupTransform(fixed_frame_, frame_, stamp));
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "dropping a scan: %s", e.what());
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto & o = base_to_fixed.getOrigin();
    std::vector<world_model::Point3> cloud;    // relative to the robot, axes of the fixed frame
    if (msg->width * msg->height > 0) {
      sensor_msgs::PointCloud2ConstIterator<float> x(*msg, "x"), y(*msg, "y"), z(*msg, "z");
      for (; x != x.end(); ++x, ++y, ++z) {
        const tf2::Vector3 b = sensor_to_base * tf2::Vector3(*x, *y, *z);
        const double range = std::hypot(b.x(), b.y());
        // written so that NaN fails
        if (range >= min_range_ && range <= forecaster_->reach() && std::isfinite(b.z())) {
          const tf2::Vector3 f = base_to_fixed.getBasis() * b;
          cloud.push_back({f.x(), f.y(), f.z()});
        }
      }
    }
    const auto ground = world_model::ground_height(cloud, max_slope_);
    std::vector<world_model::Point2> points;
    for (std::size_t k = 0; k < cloud.size(); ++k) {
      const auto & q = cloud[k];
      // Where an obstacle hides the ground, its own lowest point would pass for it: the
      // ground cannot be higher than a slope from under the robot (+ 0.1 m of error).
      const double highest = ground_height_ + 0.1 + max_slope_ * std::hypot(q[0], q[1]);
      const double height = q[2] - std::min(ground[k], highest);
      if (height >= min_height_ && height <= max_height_) {
        points.push_back({q[0] + o.x(), q[1] + o.y()});
      }
    }
    const std::int64_t stamp =
      std::int64_t{msg->header.stamp.sec} * 1000000000 + msg->header.stamp.nanosec;
    forecaster_->add_scan(stamp, std::move(points));
    constexpr std::int64_t kSlack = 5000000;   // 5 ms of stamp jitter
    if (last_stamp_ && stamp >= *last_stamp_ && stamp - *last_stamp_ < min_period_ns_ - kSlack) {
      return;
    }
    last_stamp_ = stamp;

    const tf2::Vector3 ahead = base_to_fixed.getBasis().getColumn(0);
    const auto grids = forecaster_->predict(o.x(), o.y(), std::atan2(ahead.y(), ahead.x()));
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    RCLCPP_DEBUG(get_logger(), "%d moving obstacles, %.1f ms", forecaster_->moving(), took.count());

    const auto & p = forecaster_->params();
    const std::size_t cells = static_cast<std::size_t>(p.rows) * p.cols;
    auto out = std::make_unique<world_model_msgs::msg::FutureOccupancy>();
    out->header.stamp = msg->header.stamp;
    out->header.frame_id = frame_;
    out->dt = static_cast<float>(p.dt);
    out->grids.resize(p.horizon);
    for (int t = 0; t < p.horizon; ++t) {
      auto & grid = out->grids[t];
      grid.header = out->header;
      grid.info.resolution = static_cast<float>(p.resolution);
      grid.info.width = p.cols;
      grid.info.height = p.rows;
      grid.info.origin.position.x = p.origin_x;
      grid.info.origin.position.y = p.origin_y;
      grid.info.origin.orientation.w = 1.0;
      grid.data.assign(grids.begin() + t * cells, grids.begin() + (t + 1) * cells);
    }
    pub_->publish(std::move(out));
  }

  std::mutex mutex_;
  int waiting_ = 0;                            // scans since the last one with TF
  std::string sensor_frame_;
  std::unique_ptr<world_model::LidarForecaster> forecaster_;
  std::string frame_, fixed_frame_;
  double min_height_, max_height_, ground_height_, max_slope_, min_range_;
  std::int64_t min_period_ns_;
  std::optional<std::int64_t> last_stamp_;
  rclcpp::Publisher<world_model_msgs::msg::FutureOccupancy>::SharedPtr pub_;
  std::shared_ptr<tf2_ros::Buffer> buffer_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  rclcpp::TimerBase::SharedPtr check_;
  message_filters::Subscriber<sensor_msgs::msg::PointCloud2> sub_;
  std::shared_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::PointCloud2>> filter_;
};

}  // namespace world_model_runtime

RCLCPP_COMPONENTS_REGISTER_NODE(world_model_runtime::LidarForecastNode)
