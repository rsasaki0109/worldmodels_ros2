// Camera frame in, future occupancy grids out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "world_model_cpp/occupancy_head.hpp"

namespace world_model
{

/// Borrowed 8-bit image, channels interleaved.
struct ImageView
{
  const std::uint8_t * data = nullptr;
  int height = 0;
  int width = 0;
  int channels = 3;                            // 1, or >= 3 (extra ones are ignored)
  std::size_t row_bytes = 0;                   // 0: rows are contiguous
  bool bgr = false;                            // colour order of the first three channels
};

/// Anything that turns a frame into spatial features. Implement this to run
/// your own backbone under the same head.
class Encoder
{
public:
  virtual ~Encoder() = default;
  virtual FeatureMap encode(const ImageView & image) = 0;
};

/// world_model_py's PixelEncoder: the image area-averaged to size x size.
class PixelEncoder : public Encoder
{
public:
  explicit PixelEncoder(int size = 64);
  FeatureMap encode(const ImageView & image) override;

private:
  int size_;
};

/// A JEPA image backbone from a jepa.cpp weights file (.gguf): its patch tokens for
/// the whole image, squashed to the model's square input. threads: 0 = all cores.
/// Throws std::runtime_error when the file does not load, or when the library was
/// built without -DWORLD_MODEL_CPP_JEPA=ON.
std::unique_ptr<Encoder> make_jepa_encoder(const std::string & gguf_path, int threads = 4);

/// Encoder + occupancy head + the frame history the head needs.
class OccupancyPredictor
{
public:
  OccupancyPredictor(std::unique_ptr<Encoder> encoder, OccupancyHead head);

  /// (horizon, rows, cols) OccupancyGrid values (-1 unknown, 0..100). Call once
  /// per frame, in order, at the frame spacing the head was trained at.
  std::vector<std::int8_t> predict(const ImageView & image, const std::vector<float> & ego = {});

  /// Forget earlier frames (new sequence).
  void reset();

  const OccupancyHead & head() const {return head_;}

private:
  std::unique_ptr<Encoder> encoder_;
  OccupancyHead head_;
  std::deque<OccupancyHead::Lifted> history_;  // newest last
  std::size_t depth_;
};

}  // namespace world_model
