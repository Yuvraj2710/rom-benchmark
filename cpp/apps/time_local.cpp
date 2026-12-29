// Times reduced models with several bases on one thread, without file access.
// The folder is that of local_files.hpp with basis_g.npy for each group g.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "local_files.hpp"
#include "rom/burgers.hpp"
#include "timing.hpp"

namespace {

double steepness_on_grid(const rom::BurgersSolver& transform, const Eigen::VectorXd& u) {
  const Eigen::ArrayXd energy = transform.to_spectrum(u).abs2();
  const Eigen::ArrayXd k2 = Eigen::ArrayXd::LinSpaced(energy.size(), 0.0, energy.size() - 1.0).square();
  return (k2.square() * energy).sum() / (k2 * energy).sum();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 10) {
    std::cerr << "usage: time_local <folder> <groups> <margin> <initial.npy> <nu> <dt>"
                 " <steps_per_save> <saves> <repeats>\n";
    return 2;
  }
  try {
    const std::string folder = argv[1];
    const int groups = std::stoi(argv[2]);
    rom::LocalModels local = read_local_models(folder, groups, std::stod(argv[3]));
    const Eigen::VectorXd initial = rom::read_npy(argv[4]).row(0).transpose();
    const double nu = std::stod(argv[5]), dt = std::stod(argv[6]);
    const int steps = std::stoi(argv[7]), saves = std::stoi(argv[8]), repeats = std::stoi(argv[9]);
    if (steps < 1 || saves < 1 || repeats < 1) throw std::runtime_error("counts must be positive");
    std::vector<rom::RowMatrix> bases;
    for (int g = 0; g < groups; ++g) {
      bases.push_back(rom::read_npy(folder + "/basis_" + std::to_string(g) + ".npy"));
      if (bases.back().rows() != initial.size() || bases.back().cols() != local.models[g].rank())
        throw std::runtime_error("a basis does not fit");
    }
    // Used only for its transform. The viscosity and the step do not matter.
    const rom::BurgersSolver transform({static_cast<int>(initial.size()), 1.0, 1.0});
    rom::RowMatrix fields(saves + 1, initial.size());
    report(repeats, [&] {
      // A run needs its first field in one basis only, but solve_local takes
      // all of them. The extra projections are a tiny part of the time.
      std::vector<Eigen::ArrayXd> start;
      for (const auto& basis : bases) start.push_back((basis.transpose() * initial).array());
      const rom::LocalRun run =
          rom::solve_local(local, start, steepness_on_grid(transform, initial), nu, dt, steps, saves);
      // Neighbouring rows of one group are expanded together.
      for (int first = 0; first <= saves;) {
        int last = first;
        while (last <= saves && run.group[last] == run.group[first]) ++last;
        const auto& basis = bases[run.group[first]];
        fields.middleRows(first, last - first).noalias() =
            run.states.block(first, 0, last - first, basis.cols()) * basis.transpose();
        first = last;
      }
      return fields(saves, 0);
    });
  } catch (const std::exception& error) {
    std::cerr << "time_local: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
