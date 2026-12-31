cmake_minimum_required(VERSION 3.14)
project(world_model_runtime)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(world_model_cpp REQUIRED)
find_package(world_model_msgs REQUIRED)

add_library(occupancy_component SHARED src/occupancy_node.cpp)
target_compile_features(occupancy_component PUBLIC cxx_std_17)
target_link_libraries(occupancy_component world_model_cpp::world_model_cpp)
ament_target_dependencies(occupancy_component
  rclcpp rclcpp_components sensor_msgs geometry_msgs nav_msgs world_model_msgs)
rclcpp_components_register_node(occupancy_component
  PLUGIN "world_model_runtime::OccupancyNode" EXECUTABLE occupancy_node)

add_library(lidar_forecast_component SHARED src/lidar_forecast_node.cpp)
target_compile_features(lidar_forecast_component PUBLIC cxx_std_17)
target_link_libraries(lidar_forecast_component world_model_cpp::world_model_cpp)
ament_target_dependencies(lidar_forecast_component
  rclcpp rclcpp_components sensor_msgs geometry_msgs nav_msgs message_filters tf2 tf2_ros
  world_model_msgs)
rclcpp_components_register_node(lidar_forecast_component
  PLUGIN "world_model_runtime::LidarForecastNode" EXECUTABLE lidar_forecast_node)

install(TARGETS occupancy_component lidar_forecast_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_occupancy_node test/test_occupancy_node.py
    ENV OCCUPANCY_NODE=$<TARGET_FILE:occupancy_node> TIMEOUT 120)
  ament_add_pytest_test(test_lidar_forecast_node test/test_lidar_forecast_node.py
    ENV LIDAR_FORECAST_NODE=$<TARGET_FILE:lidar_forecast_node> TIMEOUT 120)
endif()

ament_package()
