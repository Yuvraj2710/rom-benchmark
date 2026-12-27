// Solves the viscous Burgers equation from an initial field and saves snapshots.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/burgers.hpp"
#include "rom/npy.hpp"

namespace {

// The initial field is the first row of the result, after projection onto the
// kept modes.
rom::RowMatrix solve(const rom::RowMatrix& initial, double nu, double dt, int steps_per_save, int saves,
                     int output_points) {
  if (initial.rows() != 1) throw std::runtime_error("the initial field must have one row");
  if (steps_per_save < 1 || saves < 1) throw std::runtime_error("step counts must be positive");
  rom::BurgersSolver solver({static_cast<int>(initial.cols()), nu, dt});
  solver.set_state(initial.row(0).transpose());
  rom::RowMatrix snapshots(saves + 1, output_points);
  snapshots.row(0) = solver.state(output_points).transpose();
  for (int i = 1; i <= saves; ++i) {
    solver.advance(steps_per_save);
    snapshots.row(i) = solver.state(output_points).transpose();
  }
  return snapshots;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    std::cerr << "usage: burgers_solve <initial.npy> <output.npy> <nu> <dt> <steps_per_save> <saves>"
                 " [<output_points>]\n";
    return 2;
  }
  try {
    const rom::RowMatrix initial = rom::read_npy(argv[1]);
    const int output_points = argc == 8 ? std::stoi(argv[7]) : static_cast<int>(initial.cols());
    rom::write_npy(argv[2], solve(initial, std::stod(argv[3]), std::stod(argv[4]), std::stoi(argv[5]),
                                  std::stoi(argv[6]), output_points));
  } catch (const std::exception& error) {
    std::cerr << "burgers_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
