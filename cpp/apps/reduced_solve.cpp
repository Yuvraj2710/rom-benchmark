// Integrates a reduced model for many initial states, one viscosity each.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/npy.hpp"
#include "rom/reduced_model.hpp"

int main(int argc, char** argv) {
  if (argc != 10) {
    std::cerr << "usage: reduced_solve <rates.npy> <quadratic.npy> <damping.npy> <initial.npy> <nu.npy>"
                 " <output.npy> <dt> <steps_per_save> <saves>\n";
    return 2;
  }
  try {
    rom::ReducedModel model(rom::read_npy(argv[1]).row(0).transpose().array(), rom::read_npy(argv[2]));
    const rom::RowMatrix initial = rom::read_npy(argv[4]);
    const rom::RowMatrix nu = rom::read_npy(argv[5]);
    const Eigen::ArrayXd damping = rom::read_npy(argv[3]).row(0).transpose().array();
    if (nu.rows() != 1 || nu.cols() != initial.rows())
      throw std::runtime_error("need one viscosity per initial state");
    const double dt = std::stod(argv[7]);
    const int steps_per_save = std::stoi(argv[8]), saves = std::stoi(argv[9]);
    if (damping.size() != model.rank()) throw std::runtime_error("damping has the wrong rank");
    rom::RowMatrix states(initial.rows() * (saves + 1), initial.cols());
    for (Eigen::Index run = 0; run < initial.rows(); ++run)
      states.middleRows(run * (saves + 1), saves + 1) = rom::solve_reduced(
          model, initial.row(run).transpose().array(),
          nu(0, run) * model.rates() + damping, dt, steps_per_save, saves);
    rom::write_npy(argv[6], states);
  } catch (const std::exception& error) {
    std::cerr << "reduced_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
