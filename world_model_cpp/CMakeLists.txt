# Plain CMake on purpose: builds with colcon, and without any ROS install.
cmake_minimum_required(VERSION 3.14)
project(world_model_cpp VERSION 0.7.3 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WORLD_MODEL_CPP_JEPA "Run JEPA encoders through jepa.cpp (downloaded at configure time)" OFF)

find_package(ZLIB REQUIRED)

add_library(world_model_cpp SHARED src/npz.cpp src/occupancy_head.cpp src/predictor.cpp
  src/jepa_encoder.cpp src/lidar_forecast.cpp)
add_library(world_model_cpp::world_model_cpp ALIAS world_model_cpp)
target_compile_features(world_model_cpp PUBLIC cxx_std_17)
target_include_directories(world_model_cpp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(world_model_cpp PRIVATE ZLIB::ZLIB)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(world_model_cpp PRIVATE -Wall -Wextra -Wpedantic -Wno-psabi)
  # The kernels are only fast when vectorised, so keep them at -O3 in every build
  # type (a plain `colcon build` sets none). Contraction lets them use FMA.
  set_source_files_properties(src/occupancy_head.cpp src/lidar_forecast.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-ffp-contract=fast")
endif()

if(WORLD_MODEL_CPP_JEPA)
  # Linked statically into the library, so nothing else has to be installed. It is
  # compiled for this machine's CPU; add -DJEPA_NATIVE=OFF for a portable binary.
  # -DFETCHCONTENT_SOURCE_DIR_JEPA=DIR uses a local checkout (with its submodule).
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  include(FetchContent)
  FetchContent_Declare(jepa
    GIT_REPOSITORY https://github.com/aselimc/jepa.cpp.git
    GIT_TAG 9b86d3ceabaa35e279f1d056817baf7d8da660c6)  # v0.6.0
  FetchContent_MakeAvailable(jepa)
  target_link_libraries(world_model_cpp PRIVATE jepa)
  target_compile_definitions(world_model_cpp PRIVATE WORLD_MODEL_CPP_JEPA)
  if(UNIX AND NOT APPLE)
    # keep its symbols private: another library in the process may carry its own ggml
    target_link_options(world_model_cpp PRIVATE "LINKER:--exclude-libs,ALL")
  endif()
endif()

add_executable(world_model_cpp_bench tools/bench.cpp)
target_link_libraries(world_model_cpp_bench PRIVATE world_model_cpp)

install(TARGETS world_model_cpp EXPORT world_model_cppTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
# lib/<package>/ is where `ros2 run` looks
install(TARGETS world_model_cpp_bench RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES package.xml DESTINATION share/${PROJECT_NAME})
install(EXPORT world_model_cppTargets NAMESPACE world_model_cpp::
  DESTINATION share/${PROJECT_NAME}/cmake)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/world_model_cppConfigVersion.cmake COMPATIBILITY SameMinorVersion)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/world_model_cppConfig.cmake
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/world_model_cppTargets.cmake\")\n")
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/world_model_cppConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/world_model_cppConfigVersion.cmake
  DESTINATION share/${PROJECT_NAME}/cmake)

if(BUILD_TESTING)
  # the interpreter on PATH (where numpy is), not the newest one on the machine
  set(Python3_FIND_STRATEGY LOCATION)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(test_parity test/test_parity.cpp)
  target_link_libraries(test_parity PRIVATE world_model_cpp)
  # Expected values come from the Python implementation in this repository at
  # test time, so the two cannot drift apart unnoticed.
  set(FIXTURES ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
  set(JEPA_CASE "")
  if(WORLD_MODEL_CPP_JEPA)                     # needs `pip install cpp-jepa`
    set(JEPA_CASE --jepa)
  endif()
  add_test(NAME make_fixtures
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/make_fixtures.py ${FIXTURES}
      ${JEPA_CASE})
  set_tests_properties(make_fixtures PROPERTIES FIXTURES_SETUP parity)
  add_test(NAME parity COMMAND test_parity ${FIXTURES})
  set_tests_properties(parity PROPERTIES FIXTURES_REQUIRED parity)
  add_executable(test_lidar_forecast test/test_lidar_forecast.cpp)
  target_link_libraries(test_lidar_forecast PRIVATE world_model_cpp)
  add_test(NAME lidar_forecast COMMAND test_lidar_forecast)
endif()
