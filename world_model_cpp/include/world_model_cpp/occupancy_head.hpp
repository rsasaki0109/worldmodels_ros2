// C++ inference for world_model_py.occupancy_head.OccupancyHead (.npz weights).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace world_model
{

/// Spatial encoder features, (height, width, channels) row-major.
struct FeatureMap
{
  int height = 0;
  int width = 0;
  int channels = 0;
  std::vector<float> data;
};

/// Feature map (+ earlier maps + ego command) -> occupancy probability per BEV
/// cell and future step. Same semantics as the Python class; see its docstring
/// for the design. Not thread-safe: use one instance per thread.
class OccupancyHead
{
public:
  /// Throws std::runtime_error when the file is damaged or inconsistent.
  static OccupancyHead load(const std::string & npz_path);

  /// Reduced features sampled at every BEV pillar. Computed once per frame and
  /// kept, so a frame costs nothing when it is later used as an earlier one.
  using Lifted = std::vector<float>;           // (cells, heights, reduced channels)
  Lifted lift(const FeatureMap & map);

  /// (horizon, rows, cols) probabilities. `earlier`: one entry per
  /// prev_offsets(), or empty when there is no history. `ego`: the last command
  /// (at least ego_dim values), or empty for zero.
  std::vector<float> predict_proba(
    const Lifted & current, const std::vector<const Lifted *> & earlier,
    const std::vector<float> & ego) const;

  /// Probabilities -> (horizon, rows, cols) OccupancyGrid values: the calibrated
  /// threshold maps to 50, cells outside the camera's view are -1 (unknown).
  std::vector<std::int8_t> to_grids(const std::vector<float> & proba) const;

  int horizon() const {return horizon_;}
  int rows() const {return rows_;}
  int cols() const {return cols_;}
  int ego_dim() const {return ego_dim_;}
  int feature_channels() const {return static_cast<int>(ch_mu_.size());}
  double resolution() const {return resolution_;}
  std::array<double, 2> origin() const {return origin_;}
  double dt() const {return dt_;}
  const std::vector<int> & prev_offsets() const {return prev_offsets_;}

private:
  struct Layer
  {
    int in = 0, out = 0, kernel = 1, dilation = 1;
    std::vector<float> weights;                // packed in output panels
    std::vector<float> bias;                   // padded to whole panels
  };
  struct Sample                                // bilinear sample of one pillar point
  {
    std::array<int, 4> index{};
    std::array<float, 4> weight{};
    bool valid = false;
  };

  OccupancyHead() = default;
  std::vector<Sample> sample_table(const std::vector<double> & heights, int hf, int wf) const;

  std::array<double, 12> P_{};                 // base-frame point -> pixel
  int image_width_ = 0, image_height_ = 0;
  std::vector<float> ch_mu_, ch_comp_, ch_std_;
  std::vector<Layer> layers_;
  int horizon_ = 0, rows_ = 0, cols_ = 0, ego_dim_ = 0, reduced_ = 0;
  double resolution_ = 0.0, dt_ = 0.0;
  float ego_scale_ = 1.0F;
  double threshold_ = 0.5;
  std::array<double, 2> origin_{};
  std::vector<double> heights_;
  std::vector<int> prev_offsets_;

  std::vector<Sample> table_;                  // for table_hf_ x table_wf_ maps
  int table_hf_ = 0, table_wf_ = 0;
  std::vector<float> valid_;                   // (cells, heights)
  std::vector<std::uint8_t> in_view_;          // (cells)
};

}  // namespace world_model
