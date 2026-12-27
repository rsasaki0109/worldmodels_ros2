#include "world_model_cpp/occupancy_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "world_model_cpp/npz.hpp"

// Build the hot loops twice on x86-64 and pick AVX2+FMA at load time, so one
// binary is fast on any recent CPU and still runs on the baseline.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define WM_MULTIARCH __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define WM_MULTIARCH
#endif
#define WM_INLINE inline __attribute__((always_inline))

namespace world_model
{
namespace
{

// GCC/Clang vector type; lowered to whatever the target has (AVX, SSE, NEON).
typedef float V8 __attribute__((vector_size(32)));
constexpr int kLanes = 8;
constexpr int kPanel = 2 * kLanes;             // outputs computed together

WM_INLINE V8 load8(const float * p)
{
  V8 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

int panels(int outputs) {return (outputs + kPanel - 1) / kPanel;}

// One output panel for N neighbouring cells. Holding the sums in registers over
// all taps and inputs is what makes the convolution fast.
template<int N>
WM_INLINE void conv_cells(
  const float * x, std::ptrdiff_t row_stride, int in, int kernel, int dilation,
  const float * w, const float * bias, float * y, int y_stride)
{
  V8 acc[N][2];
  for (int c = 0; c < N; ++c) {
    acc[c][0] = load8(bias);
    acc[c][1] = load8(bias + kLanes);
  }
  for (int ky = 0; ky < kernel; ++ky) {
    for (int kx = 0; kx < kernel; ++kx) {
      const float * tap = x + ky * dilation * row_stride + std::ptrdiff_t{kx} * dilation * in;
      for (int i = 0; i < in; ++i, w += kPanel) {
        const V8 w0 = load8(w), w1 = load8(w + kLanes);
        for (int c = 0; c < N; ++c) {
          const float v = tap[c * in + i];
          acc[c][0] += v * w0;
          acc[c][1] += v * w1;
        }
      }
    }
  }
  for (int c = 0; c < N; ++c) {
    std::memcpy(y + c * y_stride, acc[c], sizeof(acc[c]));
  }
}

// x: padded input, y: (rows, cols, whole panels of outputs)
WM_MULTIARCH
void conv(
  const float * x, std::ptrdiff_t row_stride, int rows, int cols, int in, int out,
  int kernel, int dilation, const float * weights, const float * bias, float * y)
{
  const int np = panels(out), y_stride = np * kPanel;
  const std::ptrdiff_t panel_size = std::ptrdiff_t{kernel} * kernel * in * kPanel;
  for (int p = 0; p < np; ++p) {
    const float * w = weights + p * panel_size;
    const float * b = bias + p * kPanel;
    for (int r = 0; r < rows; ++r) {
      const float * xr = x + r * row_stride;
      float * yr = y + std::ptrdiff_t{r} * cols * y_stride + p * kPanel;
      int c = 0;
      for (; c + 4 <= cols; c += 4) {
        conv_cells<4>(xr + c * in, row_stride, in, kernel, dilation, w, b,
          yr + c * y_stride, y_stride);
      }
      for (; c < cols; ++c) {
        conv_cells<1>(xr + c * in, row_stride, in, kernel, dilation, w, b,
          yr + c * y_stride, y_stride);
      }
    }
  }
}

// exp for |x| <= 87, branch-free so that the loops below vectorise (Cephes
// polynomial, relative error ~1e-7).
WM_INLINE float exp_approx(float x)
{
  constexpr float kRound = 12582912.0F;        // 1.5 * 2^23: rounds to an integer
  const float shifted = x * 1.44269504F + kRound;
  const float n = shifted - kRound;
  const float r = (x - n * 0.693359375F) + n * 2.12194440e-4F;
  float p = 1.9875691500e-4F;
  p = p * r + 1.3981999507e-3F;
  p = p * r + 8.3334519073e-3F;
  p = p * r + 4.1665795894e-2F;
  p = p * r + 1.6666665459e-1F;
  p = p * r + 5.0000001201e-1F;
  p = p * r * r + r + 1.0F;
  std::int32_t bits;
  std::memcpy(&bits, &shifted, sizeof(bits));
  bits = static_cast<std::int32_t>(
    (static_cast<std::uint32_t>(bits) - 0x4B400000U + 127U) << 23);
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return p * scale;
}

WM_INLINE float clamp(float x, float lo, float hi)
{
  x = x < lo ? lo : x;
  return x > hi ? hi : x;
}

// 0.5 x (1 + tanh(u)) = x * sigmoid(2 u), u = sqrt(2/pi) (x + 0.044715 x^3)
WM_MULTIARCH
void gelu(float * x, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) {
    const float v = x[i];
    const float u = 1.59576912F * (v + 0.044715F * v * v * v);
    x[i] = v / (1.0F + exp_approx(clamp(-u, -80.0F, 80.0F)));
  }
}

WM_MULTIARCH
void sigmoid(float * x, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = 1.0F / (1.0F + exp_approx(clamp(-x[i], -80.0F, 80.0F)));
  }
}

// out[t, c] = sum_i (x[t, i] - mu[i]) * comp[i, c] / std[c]
WM_MULTIARCH
void reduce(
  const float * x, std::size_t tokens, int in, int out, const float * mu, const float * comp,
  const float * std, float * y)
{
  for (std::size_t t = 0; t < tokens; ++t, x += in, y += out) {
    for (int i = 0; i < in; ++i) {
      const float v = x[i] - mu[i];
      const float * row = comp + std::ptrdiff_t{i} * out;
      for (int c = 0; c < out; ++c) {
        y[c] += v * row[c];
      }
    }
    for (int c = 0; c < out; ++c) {
      y[c] /= std[c];
    }
  }
}

void require(bool ok, const std::string & what)
{
  if (!ok) {
    throw std::runtime_error("occupancy head: " + what);
  }
}

}  // namespace

OccupancyHead OccupancyHead::load(const std::string & path)
{
  const Npz z = load_npz(path);
  OccupancyHead h;

  const auto P = at(z, "camera_P").as<double>();
  const auto size = at(z, "camera_size").as<int>();
  const auto shape = at(z, "grid_shape").as<int>();
  const auto origin = at(z, "origin").as<double>();
  require(P.size() == 12 && size.size() == 2 && shape.size() == 2 && origin.size() == 2,
    "bad camera or grid description");
  std::copy(P.begin(), P.end(), h.P_.begin());
  h.image_width_ = size[0];
  h.image_height_ = size[1];
  h.rows_ = shape[0];
  h.cols_ = shape[1];
  h.origin_ = {origin[0], origin[1]};
  h.resolution_ = at(z, "resolution").item<double>();
  h.heights_ = at(z, "heights").as<double>();
  h.horizon_ = at(z, "horizon").item<int>();
  h.dt_ = at(z, "dt").item<double>();
  h.ego_dim_ = at(z, "ego_dim").item<int>();
  h.ego_scale_ = at(z, "ego_scale").item<float>();
  h.threshold_ = std::min(std::max(at(z, "threshold").item<double>(), 1e-3), 1.0 - 1e-3);
  require(h.image_width_ > 0 && h.image_height_ > 0 && h.rows_ > 0 && h.cols_ > 0 &&
    h.rows_ <= 4096 && h.cols_ <= 4096 && h.horizon_ > 0 && h.ego_dim_ >= 0 &&
    h.resolution_ > 0.0 && !h.heights_.empty(), "bad camera or grid description");

  h.ch_mu_ = at(z, "ch_mu").as<float>();
  h.ch_comp_ = at(z, "ch_comp").as<float>();
  h.ch_std_ = at(z, "ch_std").as<float>();
  h.reduced_ = static_cast<int>(h.ch_std_.size());
  require(h.reduced_ > 0 && !h.ch_mu_.empty() &&
    at(z, "ch_comp").shape == std::vector<std::size_t>{h.ch_mu_.size(), h.ch_std_.size()},
    "bad channel PCA");

  // heads saved before these fields existed: one previous frame, no dilation
  h.prev_offsets_ = z.count("prev_offsets") ? at(z, "prev_offsets").as<int>() : std::vector<int>{};
  if (h.prev_offsets_.empty()) {
    h.prev_offsets_ = {1};
  }
  require(*std::min_element(h.prev_offsets_.begin(), h.prev_offsets_.end()) >= 1,
    "prev_offsets must be >= 1");
  const auto dilations = z.count("dilations") ? at(z, "dilations").as<int>() : std::vector<int>{};

  const int k = static_cast<int>(h.heights_.size());
  int channels = (1 + static_cast<int>(h.prev_offsets_.size())) * k * h.reduced_ + k +
    h.ego_dim_ + 2;
  const int n_layers = at(z, "n_layers").item<int>();
  require(n_layers > 0, "no layers");
  for (int l = 0; l < n_layers; ++l) {
    const std::string id = std::to_string(l);
    const NpyArray W = at(z, "W" + id);
    const auto w = W.as<float>();
    const auto b = at(z, "b" + id).as<float>();
    require(W.shape.size() == 4 && W.shape[2] == W.shape[3] && W.shape[2] % 2 == 1 &&
      W.shape[1] == static_cast<std::size_t>(channels) && W.shape[0] == b.size() && !b.empty(),
      "layer " + id + " does not fit the one before it");
    Layer layer;
    layer.in = channels;
    layer.out = static_cast<int>(W.shape[0]);
    layer.kernel = static_cast<int>(W.shape[2]);
    layer.dilation = l < static_cast<int>(dilations.size()) ? dilations[l] : 1;
    require(layer.dilation >= 1, "dilations must be >= 1");
    layer.bias.assign(static_cast<std::size_t>(panels(layer.out)) * kPanel, 0.0F);
    std::copy(b.begin(), b.end(), layer.bias.begin());
    // (out, in, ky, kx) -> (panel, ky, kx, in, lane)
    const std::size_t taps = static_cast<std::size_t>(layer.kernel) * layer.kernel;
    const std::size_t in = layer.in;
    layer.weights.assign(taps * in * layer.bias.size(), 0.0F);
    for (std::size_t o = 0; o < b.size(); ++o) {
      for (std::size_t i = 0; i < in; ++i) {
        for (std::size_t t = 0; t < taps; ++t) {
          layer.weights[(((o / kPanel) * taps + t) * in + i) * kPanel + o % kPanel] =
            w[(o * in + i) * taps + t];
        }
      }
    }
    channels = layer.out;
    h.layers_.push_back(std::move(layer));
  }
  require(channels == h.horizon_, "the last layer must have one output per step");

  for (const Sample & s : h.sample_table({0.0}, h.image_height_, h.image_width_)) {
    h.in_view_.push_back(s.valid);
  }
  return h;
}

std::vector<OccupancyHead::Sample> OccupancyHead::sample_table(
  const std::vector<double> & heights, int hf, int wf) const
{
  std::vector<Sample> table;
  table.reserve(static_cast<std::size_t>(rows_) * cols_ * heights.size());
  for (int r = 0; r < rows_; ++r) {
    for (int c = 0; c < cols_; ++c) {
      const double x = origin_[0] + (c + 0.5) * resolution_;
      const double y = origin_[1] + (r + 0.5) * resolution_;
      for (const double z : heights) {
        Sample s;
        const double w = P_[8] * x + P_[9] * y + P_[10] * z + P_[11];
        const double u = (P_[0] * x + P_[1] * y + P_[2] * z + P_[3]) / w;
        const double v = (P_[4] * x + P_[5] * y + P_[6] * z + P_[7]) / w;
        s.valid = w > 1e-6 && u >= 0 && u < image_width_ && v >= 0 && v < image_height_;
        if (s.valid) {
          const double fu = u / image_width_ * wf - 0.5, fv = v / image_height_ * hf - 0.5;
          const double u0 = std::floor(fu), v0 = std::floor(fv);
          const double du = fu - u0, dv = fv - v0;
          for (int i = 0; i < 4; ++i) {
            const int oy = i / 2, ox = i % 2;
            const int iu = std::min(std::max(static_cast<int>(u0) + ox, 0), wf - 1);
            const int iv = std::min(std::max(static_cast<int>(v0) + oy, 0), hf - 1);
            s.index[i] = iv * wf + iu;
            s.weight[i] = static_cast<float>((ox ? du : 1 - du) * (oy ? dv : 1 - dv));
          }
        }
        table.push_back(s);
      }
    }
  }
  return table;
}

OccupancyHead::Lifted OccupancyHead::lift(const FeatureMap & map)
{
  const std::size_t tokens = static_cast<std::size_t>(std::max(map.height, 0)) *
    static_cast<std::size_t>(std::max(map.width, 0));
  if (tokens == 0 || map.channels != feature_channels() ||
    map.data.size() != tokens * ch_mu_.size())
  {
    throw std::invalid_argument("occupancy head: the feature map does not match this head");
  }
  if (map.height != table_hf_ || map.width != table_wf_) {
    table_ = sample_table(heights_, map.height, map.width);
    table_hf_ = map.height;
    table_wf_ = map.width;
    valid_.clear();
    for (const Sample & s : table_) {
      valid_.push_back(s.valid ? 1.0F : 0.0F);
    }
  }
  std::vector<float> z(tokens * reduced_, 0.0F);
  reduce(map.data.data(), tokens, map.channels, reduced_, ch_mu_.data(), ch_comp_.data(),
    ch_std_.data(), z.data());

  Lifted out(table_.size() * reduced_, 0.0F);
  float * y = out.data();
  for (const Sample & s : table_) {
    if (s.valid) {
      for (int i = 0; i < 4; ++i) {
        const float * src = z.data() + static_cast<std::size_t>(s.index[i]) * reduced_;
        for (int c = 0; c < reduced_; ++c) {
          y[c] += s.weight[i] * src[c];
        }
      }
    }
    y += reduced_;
  }
  return out;
}

std::vector<float> OccupancyHead::predict_proba(
  const Lifted & current, const std::vector<const Lifted *> & earlier,
  const std::vector<float> & ego) const
{
  const std::size_t cells = static_cast<std::size_t>(rows_) * cols_;
  const std::size_t k = heights_.size(), lifted = k * reduced_;
  bool ok = current.size() == cells * lifted && valid_.size() == cells * k &&
    (earlier.empty() || earlier.size() == prev_offsets_.size()) &&
    (ego.empty() || ego.size() >= static_cast<std::size_t>(ego_dim_));
  for (const Lifted * e : earlier) {
    ok = ok && e != nullptr && e->size() == current.size();
  }
  if (!ok) {
    throw std::invalid_argument("occupancy head: inputs do not match this head");
  }

  // BEV network input: current | current - earlier (each) | valid | ego | position
  int channels = layers_.front().in;
  std::vector<float> x(cells * channels);
  float * f = x.data();
  for (std::size_t cell = 0; cell < cells; ++cell) {
    const float * cur = current.data() + cell * lifted;
    f = std::copy(cur, cur + lifted, f);
    for (std::size_t p = 0; p < prev_offsets_.size(); ++p) {
      const float * old = earlier.empty() ? cur : earlier[p]->data() + cell * lifted;
      for (std::size_t i = 0; i < lifted; ++i) {
        *f++ = cur[i] - old[i];
      }
    }
    f = std::copy_n(valid_.data() + cell * k, k, f);
    for (int e = 0; e < ego_dim_; ++e) {
      *f++ = ego.empty() ? 0.0F : ego[e] * ego_scale_;
    }
    const double px = origin_[0] + (static_cast<double>(cell % cols_) + 0.5) * resolution_;
    const double py = origin_[1] + (static_cast<double>(cell / cols_) + 0.5) * resolution_;
    *f++ = static_cast<float>(px / (cols_ * resolution_));
    *f++ = static_cast<float>(py / (rows_ * resolution_ / 2));
  }

  std::vector<float> padded, y;
  int stride = channels;                       // floats per cell of x
  for (std::size_t l = 0; l < layers_.size(); ++l) {
    const Layer & layer = layers_[l];
    const int pad = layer.dilation * (layer.kernel / 2);
    const std::ptrdiff_t row = std::ptrdiff_t{cols_ + 2 * pad} * layer.in;
    const float * input = x.data();
    if (pad > 0 || stride != layer.in) {
      padded.assign(static_cast<std::size_t>(rows_ + 2 * pad) * row, 0.0F);
      for (int r = 0; r < rows_; ++r) {
        float * dst = padded.data() + (r + pad) * row + std::ptrdiff_t{pad} * layer.in;
        const float * src = x.data() + static_cast<std::size_t>(r) * cols_ * stride;
        for (int c = 0; c < cols_; ++c) {
          std::copy_n(src + std::ptrdiff_t{c} * stride, layer.in, dst + std::ptrdiff_t{c} * layer.in);
        }
      }
      input = padded.data();
    }
    stride = static_cast<int>(layer.bias.size());
    y.resize(cells * stride);
    conv(input, row, rows_, cols_, layer.in, layer.out, layer.kernel, layer.dilation,
      layer.weights.data(), layer.bias.data(), y.data());
    if (l + 1 < layers_.size()) {
      gelu(y.data(), y.size());
    }
    std::swap(x, y);
  }

  std::vector<float> proba(cells * horizon_);
  for (std::size_t cell = 0; cell < cells; ++cell) {
    for (int t = 0; t < horizon_; ++t) {
      proba[t * cells + cell] = x[cell * stride + t];
    }
  }
  sigmoid(proba.data(), proba.size());
  return proba;
}

std::vector<std::int8_t> OccupancyHead::to_grids(const std::vector<float> & proba) const
{
  const std::size_t cells = in_view_.size();
  if (proba.size() != cells * horizon_) {
    throw std::invalid_argument("occupancy head: expected (horizon, rows, cols) probabilities");
  }
  const float t = static_cast<float>(threshold_);
  const float above = static_cast<float>(1.0 - threshold_);
  std::vector<std::int8_t> out(proba.size());
  for (std::size_t i = 0; i < proba.size(); ++i) {
    const float p = proba[i];
    const float v = p <= t ? 50.0F * p / t : 50.0F + 50.0F * (p - t) / above;
    out[i] = !in_view_[i % cells] ? std::int8_t{-1} :
      static_cast<std::int8_t>(std::min(std::max(std::nearbyint(v), 0.0F), 100.0F));
  }
  return out;
}

}  // namespace world_model
