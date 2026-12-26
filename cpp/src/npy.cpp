#include "rom/npy.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>

namespace rom {

namespace {

static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8,
              "the .npy files are declared as IEEE float64");

// The header declares little-endian data, so writing raw memory from a
// big-endian machine would silently corrupt every value.
void require_little_endian() {
  const std::uint16_t probe = 1;
  unsigned char first_byte = 0;
  std::memcpy(&first_byte, &probe, 1);
  if (first_byte != 1) throw std::runtime_error("write_npy needs a little-endian machine");
}

}  // namespace

std::string npy_header(Eigen::Index rows, Eigen::Index cols) {
  std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
                     std::to_string(rows) + ", " + std::to_string(cols) + "), }";
  // The format asks for data that starts at a multiple of 64 bytes, so that
  // memory-mapped arrays are aligned.
  constexpr std::size_t preamble = 10;
  const std::size_t unpadded = preamble + dict.size() + 1;
  dict.append((64 - unpadded % 64) % 64, ' ');
  dict.push_back('\n');

  std::string header("\x93NUMPY\x01\x00", 8);
  header.push_back(static_cast<char>(dict.size() & 0xff));
  header.push_back(static_cast<char>((dict.size() >> 8) & 0xff));
  return header + dict;
}

void write_npy(const std::string& path, const RowMatrix& array) {
  require_little_endian();
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  const std::string header = npy_header(array.rows(), array.cols());
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  file.write(reinterpret_cast<const char*>(array.data()),
             static_cast<std::streamsize>(array.size() * sizeof(double)));
  file.close();
  if (!file) throw std::runtime_error("could not write " + path);
}

RowMatrix read_npy(const std::string& path) {
  require_little_endian();
  std::ifstream file(path, std::ios::binary);
  char start[10];
  if (!file.read(start, sizeof start) || std::string(start, 8) != std::string("\x93NUMPY\x01\x00", 8))
    throw std::runtime_error(path + " is not a version 1.0 npy file");
  std::string dict(static_cast<unsigned char>(start[8]) + 256u * static_cast<unsigned char>(start[9]), ' ');
  file.read(dict.data(), static_cast<std::streamsize>(dict.size()));

  static const std::regex layout(
      R"(\{'descr': '<f8', 'fortran_order': False, 'shape': \((\d+), (\d+)\), \}\s*)");
  std::smatch shape;
  if (!file || !std::regex_match(dict, shape, layout))
    throw std::runtime_error(path + " is not a 2D row-major float64 array");
  RowMatrix array(std::stoll(shape[1]), std::stoll(shape[2]));
  file.read(reinterpret_cast<char*>(array.data()),
            static_cast<std::streamsize>(array.size() * sizeof(double)));
  if (!file || file.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error(path + " does not match the size in its header");
  return array;
}

}  // namespace rom
