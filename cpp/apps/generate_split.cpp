// Solves Burgers for many initial fields and saves all snapshots of a split.
#include <atomic>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rom/burgers.hpp"
#include "rom/initial_condition.hpp"
#include "rom/npy.hpp"

namespace {

struct Settings {
  std::uint32_t seed, field_split;
  int points, stride;
  double dt;
  int steps_per_save, saves, threads;
};

// Writes snapshots of one run into its own block of rows.
void solve_run(const Settings& s, std::uint32_t index, double nu, rom::RowMatrix& out) {
  rom::BurgersSolver solver({s.points, nu, s.dt});
  solver.set_state(rom::random_initial_condition({s.seed, s.field_split, index}, s.points));
  const Eigen::Index first = static_cast<Eigen::Index>(index) * (s.saves + 1);
  for (int i = 0; i <= s.saves; ++i) {
    if (i > 0) solver.advance(s.steps_per_save);
    const Eigen::VectorXd u = solver.state();
    for (Eigen::Index j = 0; j < out.cols(); ++j) out(first + i, j) = u[j * s.stride];
  }
}

// Runs share nothing, so the result does not depend on the number of threads.
rom::RowMatrix solve_all(const Settings& s, const rom::RowMatrix& nu) {
  rom::RowMatrix out(nu.cols() * (s.saves + 1), s.points / s.stride);
  std::atomic<Eigen::Index> next{0};
  std::exception_ptr failure;
  std::mutex failure_mutex;
  const auto work = [&] {
    try {
      for (Eigen::Index i = next++; i < nu.cols(); i = next++)
        solve_run(s, static_cast<std::uint32_t>(i), nu(0, i), out);
    } catch (...) {
      const std::lock_guard<std::mutex> lock(failure_mutex);
      failure = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  for (int i = 0; i < s.threads; ++i) pool.emplace_back(work);
  for (auto& thread : pool) thread.join();
  if (failure) std::rethrow_exception(failure);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 11) {
    std::cerr << "usage: generate_split <nu.npy> <output.npy> <seed> <field_split> <points> <stride>"
                 " <dt> <steps_per_save> <saves> <threads>\n";
    return 2;
  }
  try {
    const rom::RowMatrix nu = rom::read_npy(argv[1]);
    const Settings s{static_cast<std::uint32_t>(std::stoul(argv[3])),
                     static_cast<std::uint32_t>(std::stoul(argv[4])),
                     std::stoi(argv[5]), std::stoi(argv[6]), std::stod(argv[7]),
                     std::stoi(argv[8]), std::stoi(argv[9]), std::stoi(argv[10])};
    if (nu.rows() != 1) throw std::runtime_error("viscosities must be one row");
    if (s.stride < 1 || s.points % s.stride != 0) throw std::runtime_error("stride must divide points");
    if (s.steps_per_save < 1 || s.saves < 1 || s.threads < 1)
      throw std::runtime_error("counts must be positive");
    rom::write_npy(argv[2], solve_all(s, nu));
  } catch (const std::exception& error) {
    std::cerr << "generate_split: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
