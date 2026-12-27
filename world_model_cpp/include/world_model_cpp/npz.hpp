// Minimal reader for NumPy .npz archives (stored or deflated .npy members).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace world_model
{

/// One array, always in C (row-major) order.
struct NpyArray
{
  char kind = 'f';                 // 'f' float, 'i' signed, 'u' unsigned, 'b' bool
  std::size_t item_size = 0;       // bytes per element
  std::vector<std::size_t> shape;  // empty for a scalar
  std::vector<std::uint8_t> data;

  std::size_t size() const;
  /// Element-wise conversion from any supported dtype.
  template<typename T>
  std::vector<T> as() const;
  /// The single element of a scalar or one-element array.
  template<typename T>
  T item() const;
};

using Npz = std::map<std::string, NpyArray>;

/// Throws std::runtime_error on a missing, damaged or unsupported file.
Npz load_npz(const std::string & path);

/// Member by name; throws std::runtime_error naming it when it is absent.
const NpyArray & at(const Npz & npz, const std::string & name);

}  // namespace world_model
