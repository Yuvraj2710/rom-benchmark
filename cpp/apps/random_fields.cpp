// Writes random initial fields, one per row.
#include <exception>
#include <iostream>
#include <string>

#include "rom/initial_condition.hpp"
#include "rom/npy.hpp"

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: random_fields <output.npy> <seed> <split> <count> <points>\n";
    return 2;
  }
  try {
    const auto seed = static_cast<std::uint32_t>(std::stoul(argv[2]));
    const auto split = static_cast<std::uint32_t>(std::stoul(argv[3]));
    rom::RowMatrix fields(std::stoi(argv[4]), std::stoi(argv[5]));
    for (Eigen::Index i = 0; i < fields.rows(); ++i)
      fields.row(i) = rom::random_initial_condition({seed, split, static_cast<std::uint32_t>(i)},
                                                    static_cast<int>(fields.cols()));
    rom::write_npy(argv[1], fields);
  } catch (const std::exception& error) {
    std::cerr << "random_fields: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
