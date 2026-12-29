// Runs the corrected coarse solver for many initial fields, with one viscosity
// and one row of filters each. The output holds all saved times of one run
// after the other.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/corrected_solver.hpp"

int main(int argc, char** argv) {
  if (argc != 8) {
    std::cerr << "usage: corrected_solve <initial.npy> <nu.npy> <filters.npy> <output.npy> <dt> <steps>"
                 " <output_points>\n";
    return 2;
  }
  try {
    const rom::RowMatrix initial = rom::read_npy(argv[1]), nu = rom::read_npy(argv[2]);
    const rom::RowMatrix filters = rom::read_npy(argv[3]);
    if (nu.rows() != 1 || nu.cols() != initial.rows() || filters.rows() != initial.rows())
      throw std::runtime_error("need one viscosity and one row of filters per initial field");
    const double dt = std::stod(argv[5]);
    const int steps = std::stoi(argv[6]), points = std::stoi(argv[7]);
    if (steps < 1) throw std::runtime_error("the number of steps must be positive");
    rom::RowMatrix output(initial.rows() * (steps + 1), points);
    for (Eigen::Index i = 0; i < initial.rows(); ++i) {
      rom::CorrectedSolver solver(nu(0, i), dt, rom::CorrectionFilters::from_row(filters.row(i).transpose()));
      output.middleRows(i * (steps + 1), steps + 1) = solver.solve(initial.row(i).transpose(), steps, points);
    }
    rom::write_npy(argv[4], output);
  } catch (const std::exception& error) {
    std::cerr << "corrected_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
