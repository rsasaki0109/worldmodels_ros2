#include "world_model_cpp/predictor.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace world_model
{

PixelEncoder::PixelEncoder(int size)
: size_(size)
{
  if (size < 1) {
    throw std::invalid_argument("pixel encoder: size must be positive");
  }
}

FeatureMap PixelEncoder::encode(const ImageView & image)
{
  if (!image.data || image.height < 1 || image.width < 1 ||
    (image.channels != 1 && image.channels < 3))
  {
    throw std::invalid_argument("pixel encoder: expected a non-empty image with 1 or >= 3 channels");
  }
  const std::size_t row_bytes = image.row_bytes ? image.row_bytes :
    static_cast<std::size_t>(image.width) * image.channels;
  // source range of output bin i: an area average, or the nearest pixel along an
  // axis that has fewer pixels than the map
  const auto range = [this](int i, int n) {
      if (n < size_) {
        const int at = static_cast<int>((i + 0.5) * n / size_);
        return std::pair<int, int>{at, at + 1};
      }
      return std::pair<int, int>{
        static_cast<int>(static_cast<std::int64_t>(i) * n / size_),
        static_cast<int>((static_cast<std::int64_t>(i) + 1) * n / size_)};
    };

  const bool gray = image.channels == 1;
  const int source[3] = {gray || !image.bgr ? 0 : 2, gray ? 0 : 1, gray || image.bgr ? 0 : 2};

  FeatureMap out{size_, size_, 3, std::vector<float>(static_cast<std::size_t>(size_) * size_ * 3)};
  float * y = out.data.data();
  for (int r = 0; r < size_; ++r) {
    const auto [r0, r1] = range(r, image.height);
    for (int c = 0; c < size_; ++c) {
      const auto [c0, c1] = range(c, image.width);
      std::uint64_t sum[3] = {0, 0, 0};
      for (int i = r0; i < r1; ++i) {
        const std::uint8_t * px = image.data + i * row_bytes +
          static_cast<std::size_t>(c0) * image.channels;
        for (int j = c0; j < c1; ++j, px += image.channels) {
          for (int k = 0; k < 3; ++k) {
            sum[k] += px[source[k]];
          }
        }
      }
      const double scale = 1.0 / (255.0 * (r1 - r0) * (c1 - c0));
      for (int k = 0; k < 3; ++k) {
        *y++ = static_cast<float>(static_cast<double>(sum[k]) * scale);
      }
    }
  }
  return out;
}

OccupancyPredictor::OccupancyPredictor(std::unique_ptr<Encoder> encoder, OccupancyHead head)
: encoder_(std::move(encoder)), head_(std::move(head)),
  depth_(*std::max_element(head_.prev_offsets().begin(), head_.prev_offsets().end()))
{
  if (!encoder_) {
    throw std::invalid_argument("occupancy predictor: no encoder");
  }
}

std::vector<std::int8_t> OccupancyPredictor::predict(
  const ImageView & image, const std::vector<float> & ego)
{
  auto current = head_.lift(encoder_->encode(image));
  std::vector<const OccupancyHead::Lifted *> earlier;
  if (!history_.empty()) {
    for (const int offset : head_.prev_offsets()) {
      // while the history is short, its oldest frame stands in
      const std::size_t back = std::min<std::size_t>(offset, history_.size());
      earlier.push_back(&history_[history_.size() - back]);
    }
  }
  auto grids = head_.to_grids(head_.predict_proba(current, earlier, ego));
  history_.push_back(std::move(current));
  if (history_.size() > depth_) {
    history_.pop_front();
  }
  return grids;
}

void OccupancyPredictor::reset()
{
  history_.clear();
}

}  // namespace world_model
