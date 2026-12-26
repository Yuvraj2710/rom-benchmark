// Writes a small array whose values are easy to get wrong in a file exchange.
// The Python tests read it back and compare every bit.
#include <exception>
#include <iostream>
#include <limits>

#include "rom/npy.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: npy_fixture <output.npy>\n";
    return 2;
  }
  using limits = std::numeric_limits<double>;
  rom::RowMatrix a(2, 3);
  a << 0.1, -0.0, limits::denorm_min(), limits::max(), 1.0 / 3.0, -limits::infinity();
  try {
    rom::write_npy(argv[1], a);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
