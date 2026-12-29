// Integrates reduced models with several bases for many runs, one viscosity each.
// The folder holds steepness.npy with one value per initial field, limits.npy
// (absent for one group) and, for each group g,
// rates_g.npy, quadratic_g.npy, initial_g.npy and transfer_g_h.npy to each group h.
// The first column of the output is the group, the others are the state.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rom/npy.hpp"
#include "rom/reduced_model.hpp"

int main(int argc, char** argv) {
  if (argc != 9) {
    std::cerr << "usage: local_solve <folder> <groups> <margin> <nu.npy> <output.npy> <dt>"
                 " <steps_per_save> <saves>\n";
    return 2;
  }
  try {
    const std::string folder = std::string(argv[1]) + "/";
    const int groups = std::stoi(argv[2]);
    if (groups < 1) throw std::runtime_error("need at least one group");
    const auto read = [&](const std::string& name) { return rom::read_npy(folder + name + ".npy"); };
    rom::LocalModels local{{}, {}, {}, std::stod(argv[3])};
    std::vector<rom::RowMatrix> initial;
    for (int g = 0; g < groups; ++g) {
      const std::string id = std::to_string(g);
      local.models.emplace_back(read("rates_" + id).row(0).transpose().array(), read("quadratic_" + id));
      initial.push_back(read("initial_" + id));
      local.transfer.emplace_back();
      for (int to = 0; to < groups; ++to)
        local.transfer.back().push_back(read("transfer_" + id + "_" + std::to_string(to)));
    }
    if (groups > 1) {
      const rom::RowMatrix limits = read("limits");
      local.limits.assign(limits.data(), limits.data() + limits.size());
    }
    const rom::RowMatrix nu = rom::read_npy(argv[4]), value = read("steepness");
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
