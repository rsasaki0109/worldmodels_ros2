#include "world_model_cpp/npz.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace world_model
{
namespace
{

using Bytes = std::vector<std::uint8_t>;

[[noreturn]] void fail(const std::string & what)
{
  throw std::runtime_error("npz: " + what);
}

// Little-endian unsigned read with a bounds check.
std::uint32_t read_le(const Bytes & b, std::size_t at, std::size_t n)
{
  if (at > b.size() || n > b.size() - at) {
    fail("truncated file");
  }
  std::uint32_t v = 0;
  for (std::size_t i = 0; i < n; ++i) {
    v |= static_cast<std::uint32_t>(b[at + i]) << (8 * i);
  }
  return v;
}

Bytes inflate_raw(const std::uint8_t * src, std::size_t n, std::size_t out_size)
{
  Bytes out(out_size);
  std::uint8_t empty = 0;
  z_stream zs{};
  if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
    fail("zlib init failed");
  }
  zs.next_in = const_cast<Bytef *>(src);
  zs.avail_in = static_cast<uInt>(n);
  zs.next_out = out.empty() ? &empty : out.data();
  zs.avail_out = static_cast<uInt>(out_size);
  const int rc = inflate(&zs, Z_FINISH);
  const bool ok = rc == Z_STREAM_END && zs.total_out == out_size;
  inflateEnd(&zs);
  if (!ok) {
    fail("damaged compressed member");
  }
  return out;
}

// Text following `'key':` in the .npy header dict.
std::string header_value(const std::string & header, const std::string & key)
{
  const auto k = header.find("'" + key + "'");
  const auto colon = k == std::string::npos ? k : header.find(':', k);
  if (colon == std::string::npos) {
    fail("npy header has no '" + key + "'");
  }
  const auto start = header.find_first_not_of(' ', colon + 1);
  return start == std::string::npos ? "" : header.substr(start);
}

NpyArray parse_npy(const Bytes & b)
{
  if (b.size() < 10 || std::memcmp(b.data(), "\x93NUMPY", 6) != 0) {
    fail("member is not a .npy array");
  }
  const std::size_t len_bytes = b[6] == 1 ? 2 : 4;
  const std::size_t header_at = 8 + len_bytes;
  const std::size_t header_len = read_le(b, 8, len_bytes);
  if (header_at > b.size() || header_len > b.size() - header_at) {
    fail("truncated npy header");
  }
  const std::string header(b.begin() + header_at, b.begin() + header_at + header_len);

  NpyArray a;
  const std::string descr = header_value(header, "descr");       // e.g. '<f4',
  if (descr.size() < 4 || descr[0] != '\'' || (descr[1] != '<' && descr[1] != '|')) {
    fail("unsupported dtype " + descr.substr(0, 8));
  }
  a.kind = descr[2];
  a.item_size = static_cast<std::size_t>(descr[3] - '0');
  const bool size_ok = a.kind == 'f' ? (a.item_size == 4 || a.item_size == 8) :
    a.kind == 'b' ? a.item_size == 1 :
    (a.kind == 'i' || a.kind == 'u') &&
    (a.item_size == 1 || a.item_size == 2 || a.item_size == 4 || a.item_size == 8);
  if (!size_ok || descr[4] != '\'') {
    fail("unsupported dtype " + descr.substr(0, 8));
  }

  const std::string shape = header_value(header, "shape");       // e.g. (3, 4),
  std::size_t count = 1;
  for (std::size_t i = 1; i < shape.size() && shape[i] != ')'; ) {
    if (shape[i] < '0' || shape[i] > '9') {
      ++i;
      continue;
    }
    std::size_t dim = 0;
    for (; i < shape.size() && shape[i] >= '0' && shape[i] <= '9'; ++i) {
      dim = dim * 10 + static_cast<std::size_t>(shape[i] - '0');
      if (dim > b.size()) {
        fail("array larger than its data");
      }
    }
    a.shape.push_back(dim);
    count *= dim;
    if (count > b.size()) {
      fail("array larger than its data");
    }
  }
  const std::size_t data_at = header_at + header_len;
  if (count * a.item_size != b.size() - data_at) {
    fail("array size does not match its shape");
  }

  const std::uint8_t * src = b.data() + data_at;
  a.data.assign(src, src + count * a.item_size);
  if (header_value(header, "fortran_order").rfind("True", 0) == 0 && a.shape.size() > 1) {
    // element (i0, i1, ...) sits at i0 + n0 * (i1 + n1 * (...)) in the file
    std::vector<std::size_t> ix(a.shape.size(), 0);
    for (std::size_t c = 0; c < count; ++c) {
      std::size_t f = 0;
      for (std::size_t d = a.shape.size(); d-- > 0; ) {
        f = f * a.shape[d] + ix[d];
      }
      std::memcpy(a.data.data() + c * a.item_size, src + f * a.item_size, a.item_size);
      for (std::size_t d = a.shape.size(); d-- > 0; ) {
        if (++ix[d] < a.shape[d]) {
          break;
        }
        ix[d] = 0;
      }
    }
  }
  return a;
}

template<typename From, typename To>
std::vector<To> convert(const Bytes & data)
{
  std::vector<To> out(data.size() / sizeof(From));
  for (std::size_t i = 0; i < out.size(); ++i) {
    From v;
    std::memcpy(&v, data.data() + i * sizeof(From), sizeof(From));
    out[i] = static_cast<To>(v);
  }
  return out;
}

}  // namespace

std::size_t NpyArray::size() const
{
  return item_size ? data.size() / item_size : 0;
}

template<typename T>
std::vector<T> NpyArray::as() const
{
  if (kind == 'f') {
    return item_size == 4 ? convert<float, T>(data) : convert<double, T>(data);
  }
  if (kind == 'i') {
    switch (item_size) {
      case 1: return convert<std::int8_t, T>(data);
      case 2: return convert<std::int16_t, T>(data);
      case 4: return convert<std::int32_t, T>(data);
      default: return convert<std::int64_t, T>(data);
    }
  }
  switch (item_size) {
    case 1: return convert<std::uint8_t, T>(data);
    case 2: return convert<std::uint16_t, T>(data);
    case 4: return convert<std::uint32_t, T>(data);
    default: return convert<std::uint64_t, T>(data);
  }
}

template<typename T>
T NpyArray::item() const
{
  if (size() != 1) {
    fail("expected a single value");
  }
  return as<T>()[0];
}

template std::vector<float> NpyArray::as<float>() const;
template std::vector<double> NpyArray::as<double>() const;
template std::vector<int> NpyArray::as<int>() const;
template std::vector<std::int8_t> NpyArray::as<std::int8_t>() const;
template std::vector<std::uint8_t> NpyArray::as<std::uint8_t>() const;
template float NpyArray::item<float>() const;
template double NpyArray::item<double>() const;
template int NpyArray::item<int>() const;

Npz load_npz(const std::string & path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    fail("cannot open " + path);
  }
  const Bytes b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  // end-of-central-directory record: 22 bytes plus an optional comment
  std::size_t eocd = b.size();
  if (b.size() >= 22) {
    const std::size_t lowest = b.size() - 22 > 0xffff ? b.size() - 22 - 0xffff : 0;
    for (std::size_t i = b.size() - 22 + 1; i-- > lowest; ) {
      if (read_le(b, i, 4) == 0x06054b50) {
        eocd = i;
        break;
      }
    }
  }
  if (eocd == b.size()) {
    fail(path + " is not a zip archive");
  }

  Npz out;
  const std::size_t entries = read_le(b, eocd + 10, 2);
  std::size_t at = read_le(b, eocd + 16, 4);
  for (std::size_t e = 0; e < entries; ++e) {
    if (read_le(b, at, 4) != 0x02014b50) {
      fail("damaged central directory");
    }
    const auto method = read_le(b, at + 10, 2);
    const auto crc = read_le(b, at + 16, 4);
    const std::size_t packed = read_le(b, at + 20, 4);
    const std::size_t unpacked = read_le(b, at + 24, 4);
    const std::size_t name_len = read_le(b, at + 28, 2);
    const std::size_t extra_len = read_le(b, at + 30, 2);
    const std::size_t comment_len = read_le(b, at + 32, 2);
    const std::size_t local = read_le(b, at + 42, 4);
    if (at + 46 + name_len > b.size()) {
      fail("truncated file");
    }
    std::string name(b.begin() + at + 46, b.begin() + at + 46 + name_len);
    at += 46 + name_len + extra_len + comment_len;

    const std::size_t data_at =
      local + 30 + std::size_t{read_le(b, local + 26, 2)} + read_le(b, local + 28, 2);
    if (data_at > b.size() || packed > b.size() - data_at) {
      fail("truncated file (or zip64, which is not supported)");
    }
    // deflate cannot expand more than ~1032x, so a larger claim is a damaged file
    if (unpacked / 1100 > packed) {
      fail("damaged member size");
    }
    Bytes raw;
    if (method == 0 && packed == unpacked) {
      raw.assign(b.begin() + data_at, b.begin() + data_at + packed);
    } else if (method == 8) {
      raw = inflate_raw(b.data() + data_at, packed, unpacked);
    } else {
      fail("unsupported compression of " + name);
    }
    if (crc32(0, raw.data(), static_cast<uInt>(raw.size())) != crc) {
      fail("checksum mismatch in " + name);
    }
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
      name.resize(name.size() - 4);
    }
    out[name] = parse_npy(raw);
  }
  return out;
}

const NpyArray & at(const Npz & npz, const std::string & name)
{
  const auto it = npz.find(name);
  if (it == npz.end()) {
    fail("missing array '" + name + "'");
  }
  return it->second;
}

}  // namespace world_model
