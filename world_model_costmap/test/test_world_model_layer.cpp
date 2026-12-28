#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/buffer.h"
#include "world_model_costmap/world_model_layer.hpp"

// Nav2's recovery behaviours clear the costmap, which resets every layer. A
// layer that never reports itself current again blocks all later planning.
TEST(WorldModelLayer, IsCurrentAgainOnTheUpdateAfterAReset)
{
  for (const bool enabled : {true, false}) {
    rclcpp::NodeOptions options;
    options.append_parameter_override("wm.enabled", enabled);
    auto node = std::make_shared<nav2_util::LifecycleNode>("test_layer", "", options);
    tf2_ros::Buffer tf(node->get_clock());
    nav2_costmap_2d::LayeredCostmap layers("odom", true, false);
    layers.resizeMap(20, 20, 0.1, 0.0, 0.0);
    auto layer = std::make_shared<world_model_costmap::WorldModelLayer>();
    layer->initialize(&layers, "wm", &tf, node, nullptr);
    layers.addPlugin(layer);

    layers.updateMap(0.0, 0.0, 0.0);
    EXPECT_TRUE(layer->isCurrent());
    layer->reset();
    EXPECT_FALSE(layer->isCurrent());
    layers.updateMap(0.0, 0.0, 0.0);           // no prediction has arrived yet
    EXPECT_TRUE(layer->isCurrent()) << "enabled=" << enabled;
  }
}

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
