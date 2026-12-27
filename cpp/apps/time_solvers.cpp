// Times the full and the reduced solver on one thread, without file access.
// Prints a JSON list with the seconds of every repetition.
#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/burgers.hpp"
#include "rom/npy.hpp"
#include "rom/reduced_model.hpp"

namespace {

// The checksum is printed so that the compiler cannot drop the work.
void report(int repeats, const std::function<double()>& run) {
  double checksum = run();  // not timed: fills caches and transform plans
  std::cout << "{\"seconds\": [";
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    checksum += run();
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << (i ? ", " : "") << elapsed.count();
  }
  std::cout << "], \"checksum\": " << checksum << "}\n";
}

// From an initial field to all saved fields, including the set-up of the solver.
// The fields have as many points as the output has columns.
double full_run(const Eigen::VectorXd& initial, double nu, double dt, int steps_per_save, int saves,
                rom::RowMatrix& fields) {
  rom::BurgersSolver solver({static_cast<int>(initial.size()), nu, dt});
  solver.set_state(initial);
  const int points = static_cast<int>(fields.cols());
  fields.row(0) = solver.state(points).transpose();
  for (int i = 1; i <= saves; ++i) {
    solver.advance(steps_per_save);
    fields.row(i) = solver.state(points).transpose();
  }
  return fields(saves, 0);
}

// The same for the reduced model: projection, time integration and expansion
// of every saved state to the grid.
double reduced_run(rom::ReducedModel& model, const rom::RowMatrix& basis, const Eigen::VectorXd& initial,
                   double nu, double dt, int steps_per_save, int saves, rom::RowMatrix& fields) {
  const Eigen::VectorXd a = basis.transpose() * initial;
  const rom::RowMatrix states =
      rom::solve_reduced(model, a.array(), nu * model.rates(), dt, steps_per_save, saves);
  fields.noalias() = states * basis.transpose();
  return fields(saves, 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8 && argc != 10) {
    std::cerr << "usage: time_solvers <initial.npy> <nu> <dt> <steps_per_save> <saves> <repeats>"
                 " [<output_points> | <basis.npy> <rates.npy> <quadratic.npy>]\n";
    return 2;
  }
  try {
    const Eigen::VectorXd initial = rom::read_npy(argv[1]).row(0).transpose();
    const double nu = std::stod(argv[2]), dt = std::stod(argv[3]);
    const int steps = std::stoi(argv[4]), saves = std::stoi(argv[5]), repeats = std::stoi(argv[6]);
    if (steps < 1 || saves < 1 || repeats < 1) throw std::runtime_error("counts must be positive");
    const Eigen::Index output_points = argc == 8 ? std::stoi(argv[7]) : initial.size();
    rom::RowMatrix fields(saves + 1, output_points);
    if (argc != 10) {
      report(repeats, [&] { return full_run(initial, nu, dt, steps, saves, fields); });
    } else {
      const rom::RowMatrix basis = rom::read_npy(argv[7]);
      if (basis.rows() != initial.size()) throw std::runtime_error("basis does not fit the field");
      rom::ReducedModel model(rom::read_npy(argv[8]).row(0).transpose().array(), rom::read_npy(argv[9]));
      report(repeats, [&] { return reduced_run(model, basis, initial, nu, dt, steps, saves, fields); });
    }
  } catch (const std::exception& error) {
    std::cerr << "time_solvers: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
