#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "rom/npy.hpp"

TEST_CASE("npy header follows the version 1.0 layout") {
  for (const auto cols : {1, 7, 1024, 123456789}) {
    const std::string h = rom::npy_header(3, cols);
    REQUIRE(h.substr(0, 8) == std::string("\x93NUMPY\x01\x00", 8));
    const auto low = static_cast<unsigned char>(h[8]);
    const auto high = static_cast<unsigned char>(h[9]);
    REQUIRE(h.size() == 10u + low + 256u * high);
    REQUIRE(h.size() % 64 == 0);
    REQUIRE(h.back() == '\n');
    REQUIRE(h.find("'shape': (3, " + std::to_string(cols) + ")") != std::string::npos);
  }
}

TEST_CASE("npy payload is the array in row-major order") {
  const auto path = std::filesystem::temp_directory_path() / "rom_benchmark_payload.npy";
  rom::RowMatrix a(2, 2);
  a << 1.0, 2.0, 3.0, 4.0;
  rom::write_npy(path.string(), a);

  std::ifstream file(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)), {});
  file.close();
  std::filesystem::remove(path);

  const std::size_t offset = rom::npy_header(2, 2).size();
  REQUIRE(bytes.size() == offset + 4 * sizeof(double));
  double values[4];
  std::memcpy(values, bytes.data() + offset, sizeof values);
  for (int i = 0; i < 4; ++i) REQUIRE(values[i] == i + 1.0);
}

TEST_CASE("writing to a missing folder is an error") {
  REQUIRE_THROWS_AS(rom::write_npy("/no/such/folder/a.npy", rom::RowMatrix::Zero(1, 1)),
                    std::runtime_error);
}

TEST_CASE("read_npy returns what was written and refuses damaged files") {
  const auto path = std::filesystem::temp_directory_path() / "rom_benchmark_read.npy";
  rom::RowMatrix a(2, 3);
  a << 0.1, -2.0, 1e-300, 4.0, 1.0 / 3.0, 1e300;
  rom::write_npy(path.string(), a);
  REQUIRE(rom::read_npy(path.string()) == a);

  std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
  REQUIRE_THROWS_AS(rom::read_npy(path.string()), std::runtime_error);
  std::filesystem::remove(path);
  REQUIRE_THROWS_AS(rom::read_npy(path.string()), std::runtime_error);
}
