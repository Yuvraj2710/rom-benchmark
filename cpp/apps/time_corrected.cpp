// Times the corrected coarse solver on one thread, without file access, from an
// initial field to all saved fields. Prints the seconds of every repetition.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/corrected_solver.hpp"
#include "timing.hpp"

int main(int argc, char** argv) {
  if (argc != 8) {
    std::cerr << "usage: time_corrected <initial.npy> <nu> <filters.npy> <dt> <steps> <repeats>"
                 " <output_points>\n";
    return 2;
  }
  try {
    const Eigen::VectorXd initial = rom::read_npy(argv[1]).row(0).transpose();
    const double nu = std::stod(argv[2]), dt = std::stod(argv[4]);
    const rom::CorrectionFilters filters =
        rom::CorrectionFilters::from_row(rom::read_npy(argv[3]).row(0).transpose());
    const int steps = std::stoi(argv[5]), repeats = std::stoi(argv[6]), points = std::stoi(argv[7]);
    if (steps < 1 || repeats < 1) throw std::runtime_error("counts must be positive");
    report(repeats, [&] {
      rom::CorrectedSolver solver(nu, dt, filters);
      return solver.solve(initial, steps, points)(steps, 0);
    });
  } catch (const std::exception& error) {
    std::cerr << "time_corrected: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
