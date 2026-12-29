// Integrates reduced models with several bases for many runs, one viscosity each.
// The folder is that of local_files.hpp with steepness.npy, one value per initial
// field, and initial_g.npy, those fields in the basis of each group g.
// The first column of the output is the group, the others are the state.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "local_files.hpp"

int main(int argc, char** argv) {
  if (argc != 9) {
    std::cerr << "usage: local_solve <folder> <groups> <margin> <nu.npy> <output.npy> <dt>"
                 " <steps_per_save> <saves>\n";
    return 2;
  }
  try {
    const std::string folder = argv[1];
    const int groups = std::stoi(argv[2]);
    rom::LocalModels local = read_local_models(folder, groups, std::stod(argv[3]));
    std::vector<rom::RowMatrix> initial;
    for (int g = 0; g < groups; ++g)
      initial.push_back(rom::read_npy(folder + "/initial_" + std::to_string(g) + ".npy"));
    const rom::RowMatrix nu = rom::read_npy(argv[4]), value = rom::read_npy(folder + "/steepness.npy");
    if (value.rows() != 1 || value.cols() != nu.cols())
      throw std::runtime_error("need one steepness per initial state");
    for (const auto& states : initial)
      if (nu.rows() != 1 || states.rows() != nu.cols())
        throw std::runtime_error("need one viscosity per initial state");
    const double dt = std::stod(argv[6]);
    const int steps_per_save = std::stoi(argv[7]), saves = std::stoi(argv[8]);
    rom::RowMatrix output;
    for (Eigen::Index i = 0; i < nu.cols(); ++i) {
      std::vector<Eigen::ArrayXd> start;
      for (const auto& states : initial) start.push_back(states.row(i).transpose().array());
      const rom::LocalRun run = rom::solve_local(local, start, value(0, i), nu(0, i), dt, steps_per_save, saves);
      if (i == 0) output.resize(nu.cols() * (saves + 1), 1 + run.states.cols());
      for (int j = 0; j <= saves; ++j) output(i * (saves + 1) + j, 0) = run.group[j];
      output.block(i * (saves + 1), 1, saves + 1, run.states.cols()) = run.states;
    }
    rom::write_npy(argv[5], output);
  } catch (const std::exception& error) {
    std::cerr << "local_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
