// A JEPA backbone as an Encoder, on jepa.cpp (built with -DWORLD_MODEL_CPP_JEPA=ON).
#include <stdexcept>
#include <string>

#include "world_model_cpp/predictor.hpp"

#ifdef WORLD_MODEL_CPP_JEPA
#include <algorithm>
#include <utility>

#include "jepa.h"

namespace world_model
{
namespace
{

template<auto Free>
struct Deleter
{
  template<typename T>
  void operator()(T * p) const {Free(p);}
};
using Floats = std::unique_ptr<float, Deleter<jepa_free>>;

[[noreturn]] void fail(const std::string & what)
{
  std::string why = jepa_error_text();
  why.erase(why.find_last_not_of(" \n") + 1);
  throw std::runtime_error("jepa encoder: " + what + (why.empty() ? "" : ": " + why));
}

class JepaEncoder : public Encoder
{
public:
  JepaEncoder(const std::string & path, int threads)
  {
    jepa_error_reset();
    model_.reset(jepa_model_load(path.c_str(), false));
    if (!model_) {
      fail("cannot load " + path);
    }
    auto params = jepa_context_default_params();
    params.n_threads = std::max(0, threads);
    context_.reset(jepa_context_new(model_.get(), params));
    if (!context_) {
      fail("cannot create a context");
    }
    // The head's camera geometry spans the whole image, so squash it to the input
    // size; the model's own recipe may crop the sides off.
    pre_ = jepa_preprocess_default_params(model_.get());
    pre_.resize_mode = JEPA_RESIZE_SQUASH;
    pre_.resize_short = pre_.crop = jepa_model_img_size(model_.get());
    prefix_ = jepa_model_n_prefix_tokens(model_.get());
    tokens_ = jepa_token_grid(
      model_.get(), 1, pre_.crop, pre_.crop, nullptr, &rows_, &cols_);
    if (tokens_ != prefix_ + std::int64_t{rows_} * cols_ || rows_ < 1 || cols_ < 1) {
      throw std::runtime_error("jepa encoder: " + path + " does not take single images");
    }
  }

  FeatureMap encode(const ImageView & image) override
  {
    if (!image.data || image.height < 1 || image.width < 1 ||
      (image.channels != 1 && image.channels < 3))
    {
      throw std::invalid_argument(
              "jepa encoder: expected a non-empty image with 1 or >= 3 channels");
    }
    const std::size_t row_bytes = image.row_bytes ? image.row_bytes :
      static_cast<std::size_t>(image.width) * image.channels;
    const bool gray = image.channels == 1;
    const int source[3] = {gray || !image.bgr ? 0 : 2, gray ? 0 : 1, gray || image.bgr ? 0 : 2};
    rgb_.resize(static_cast<std::size_t>(image.height) * image.width * 3);
    std::uint8_t * to = rgb_.data();
    for (int r = 0; r < image.height; ++r) {
      const std::uint8_t * px = image.data + r * row_bytes;
      for (int c = 0; c < image.width; ++c, px += image.channels) {
        for (const int k : source) {
          *to++ = px[k];
        }
      }
    }

    jepa_error_reset();
    int h = 0, w = 0;
    const Floats input(jepa_preprocess_image_rgb_ex(
        &pre_, rgb_.data(), image.height, image.width, &h, &w));
    if (!input) {
      fail("preprocessing failed");
    }
    const jepa_input in{input.get(), 1, 3, 1, h, w};
    jepa_output out{};
    const int status = jepa_encode(context_.get(), &in, &out);
    const Floats tokens(out.data);
    if (status != 0 || !tokens || out.n_tokens != tokens_) {
      fail("encoding failed");
    }
    const float * first = tokens.get() + prefix_ * out.dim;
    return {rows_, cols_, static_cast<int>(out.dim),
      std::vector<float>(first, first + std::int64_t{rows_} * cols_ * out.dim)};
  }

private:
  // the context must go first, so it is declared last
  std::unique_ptr<jepa_model, Deleter<jepa_model_free>> model_;
  std::unique_ptr<jepa_context, Deleter<jepa_context_free>> context_;
  jepa_preprocess_params pre_{};
  int prefix_ = 0, rows_ = 0, cols_ = 0;
  std::int64_t tokens_ = 0;
  std::vector<std::uint8_t> rgb_;
};

}  // namespace

std::unique_ptr<Encoder> make_jepa_encoder(const std::string & gguf_path, int threads)
{
  return std::make_unique<JepaEncoder>(gguf_path, threads);
}

}  // namespace world_model
#else
namespace world_model
{

std::unique_ptr<Encoder> make_jepa_encoder(const std::string &, int)
{
  throw std::runtime_error(
          "world_model_cpp was built without JEPA support; rebuild it with "
          "-DWORLD_MODEL_CPP_JEPA=ON");
}

}  // namespace world_model
#endif
