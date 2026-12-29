// Camera image (+ velocity command) -> FutureOccupancy, in one node.
//
// Does the work of world_model_py's bag_relay + runtime_node for an occupancy
// head on the `pixels` encoder or a JEPA (jepa.cpp), and publishes on the same topic.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "world_model_cpp/predictor.hpp"
#include "world_model_msgs/msg/future_occupancy.hpp"

namespace world_model_runtime
{
namespace
{

// "pixels" (64x64) or "pixels-N", as in world_model_py
int pixel_map_size(const std::string & model_id)
{
  if (model_id == "pixels") {
    return 64;
  }
  const std::string digits = model_id.rfind("pixels-", 0) == 0 ? model_id.substr(7) : "";
  if (digits.empty() || digits.size() > 4 ||
    digits.find_first_not_of("0123456789") != std::string::npos)
  {
    throw std::invalid_argument(
            "model_id '" + model_id + "': only pixels, pixels-N and jepa.cpp .gguf files run "
            "in C++; use world_model_py's runtime_node for other encoders");
  }
  return std::stoi(digits);
}

// a pixels id as above, or the path of a jepa.cpp weights file
std::unique_ptr<world_model::Encoder> make_encoder(const std::string & model_id, int threads)
{
  const std::string suffix = ".gguf";
  if (model_id.size() > suffix.size() &&
    model_id.compare(model_id.size() - suffix.size(), suffix.size(), suffix) == 0)
  {
    return world_model::make_jepa_encoder(model_id, threads);
  }
  return std::make_unique<world_model::PixelEncoder>(pixel_map_size(model_id));
}

std::optional<world_model::ImageView> view(const sensor_msgs::msg::Image & msg)
{
  world_model::ImageView v;
  const std::string & e = msg.encoding;
  v.channels = e == "mono8" ? 1 : e == "rgb8" || e == "bgr8" ? 3 :
    e == "rgba8" || e == "bgra8" ? 4 : 0;
  v.bgr = e == "bgr8" || e == "bgra8";
  v.data = msg.data.data();
  v.height = static_cast<int>(msg.height);
  v.width = static_cast<int>(msg.width);
  const std::size_t packed = std::size_t{msg.width} * static_cast<std::size_t>(v.channels);
  v.row_bytes = msg.step ? msg.step : packed;
  if (v.channels == 0 || v.height < 1 || v.width < 1 || v.row_bytes < packed ||
    msg.data.size() / v.row_bytes < msg.height)
  {
    return std::nullopt;
  }
  return v;
}

}  // namespace

class OccupancyNode : public rclcpp::Node
{
public:
  explicit OccupancyNode(const rclcpp::NodeOptions & options)
  : Node("world_model_runtime", options)
  {
    const auto head_path = declare_parameter<std::string>("occupancy_head", "");
    const auto model_id = declare_parameter<std::string>("model_id", "pixels");
    // CPU threads for a JEPA encoder, 0 = all cores (pixels and the head use one)
    const auto threads = declare_parameter<int>("encoder_threads", 4);
    frame_ = declare_parameter<std::string>("occupancy_frame", "base_link");
    // steps to publish; 0 = all the head predicts
    const auto horizon = declare_parameter<int>("horizon", 0);
    // Frames closer than this (s, by stamp) to the last used one are dropped:
    // match the frame spacing the head was trained at. 0 uses every frame.
    min_period_ns_ = static_cast<std::int64_t>(declare_parameter<double>("min_period", 0.0) * 1e9);

    if (head_path.empty()) {
      throw std::invalid_argument("parameter occupancy_head (a trained .npz) is required");
    }
    auto head = world_model::OccupancyHead::load(head_path);
    if (head.ego_dim() > 2) {
      throw std::invalid_argument("the head needs more than [linear.x, angular.z] as ego input");
    }
    auto encoder = make_encoder(model_id, static_cast<int>(threads));
    // Encoding a blank image finds a mismatch now rather than at the first frame.
    const std::vector<std::uint8_t> blank(64 * 64 * 3);
    const int channels = encoder->encode({blank.data(), 64, 64, 3, 0, false}).channels;
    if (head.feature_channels() != channels) {
      throw std::invalid_argument(
              "the head was not trained on this encoder: it expects " +
              std::to_string(head.feature_channels()) + " feature channels, '" + model_id +
              "' gives " + std::to_string(channels));
    }
    steps_ = horizon > 0 ? std::min(static_cast<int>(horizon), head.horizon()) : head.horizon();
    predictor_ = std::make_unique<world_model::OccupancyPredictor>(
      std::move(encoder), std::move(head));

    pub_ = create_publisher<world_model_msgs::msg::FutureOccupancy>("~/future_occupancy", 10);
    // Depth 1: always predict from the freshest frame. Best effort also matches
    // reliable publishers; override through the qos_overrides parameters.
    rclcpp::SubscriptionOptions qos_options;
    qos_options.qos_overriding_options = rclcpp::QosOverridingOptions::with_default_policies();
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "image", rclcpp::SensorDataQoS().keep_last(1),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {on_image(*msg);}, qos_options);
    cmd_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "cmd_vel", 1, [this](geometry_msgs::msg::Twist::ConstSharedPtr msg) {
        ego_ = {static_cast<float>(msg->linear.x), static_cast<float>(msg->angular.z)};
      });
    RCLCPP_INFO(get_logger(), "occupancy head %s: %dx%d cells, %d of %d steps of %.2f s",
      head_path.c_str(), predictor_->head().rows(), predictor_->head().cols(), steps_,
      predictor_->head().horizon(), predictor_->head().dt());
  }

private:
  void on_image(const sensor_msgs::msg::Image & msg)
  {
    const std::int64_t stamp =
      std::int64_t{msg.header.stamp.sec} * 1000000000 + msg.header.stamp.nanosec;
    const std::int64_t gap = last_stamp_ ? stamp - *last_stamp_ : 0;
    constexpr std::int64_t kSlack = 5000000;   // 5 ms of stamp jitter
    if (last_stamp_ && gap >= 0 && gap < min_period_ns_ - kSlack) {
      return;
    }
    const auto image = view(msg);
    if (!image) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "ignoring image: encoding '%s', %ux%u, %zu bytes", msg.encoding.c_str(), msg.width,
        msg.height, msg.data.size());
      return;
    }
    if (last_stamp_ && gap < 0) {
      RCLCPP_INFO(get_logger(), "time went backwards: forgetting earlier frames");
      predictor_->reset();
    }
    last_stamp_ = stamp;

    const auto start = std::chrono::steady_clock::now();
    const auto grids = predictor_->predict(*image, ego_);
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    RCLCPP_DEBUG(get_logger(), "predicted in %.1f ms", took.count());

    const auto & head = predictor_->head();
    const std::size_t cells = static_cast<std::size_t>(head.rows()) * head.cols();
    auto out = std::make_unique<world_model_msgs::msg::FutureOccupancy>();
    out->header.stamp = msg.header.stamp;
    out->header.frame_id = frame_;
    out->dt = static_cast<float>(head.dt());
    out->grids.resize(steps_);
    for (int t = 0; t < steps_; ++t) {
      auto & grid = out->grids[t];
      grid.header = out->header;
      grid.info.resolution = static_cast<float>(head.resolution());
      grid.info.width = head.cols();
      grid.info.height = head.rows();
      grid.info.origin.position.x = head.origin()[0];
      grid.info.origin.position.y = head.origin()[1];
      grid.info.origin.orientation.w = 1.0;
      grid.data.assign(grids.begin() + t * cells, grids.begin() + (t + 1) * cells);
    }
    pub_->publish(std::move(out));
  }

  std::unique_ptr<world_model::OccupancyPredictor> predictor_;
  std::string frame_;
  int steps_ = 0;
  std::int64_t min_period_ns_ = 0;
  std::optional<std::int64_t> last_stamp_;
  std::vector<float> ego_;                     // empty until the first command
  rclcpp::Publisher<world_model_msgs::msg::FutureOccupancy>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
};

}  // namespace world_model_runtime

RCLCPP_COMPONENTS_REGISTER_NODE(world_model_runtime::OccupancyNode)
