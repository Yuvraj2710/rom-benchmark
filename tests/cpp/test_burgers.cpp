#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "rom/burgers.hpp"

namespace {

constexpr double pi = 3.14159265358979323846;

Eigen::ArrayXd grid(int points) {
  return Eigen::ArrayXd::LinSpaced(points, 0.0, 2.0 * pi * (points - 1) / points);
}

// Every kept mode is active, so any aliasing error would show.
rom::BurgersSolver::Spectrum full_band_spectrum(const rom::BurgersSolver& solver, int points) {
  rom::BurgersSolver::Spectrum s = rom::BurgersSolver::Spectrum::Zero(points / 2 + 1);
  s[0] = 0.3;
  for (int k = 1; k <= solver.cutoff(); ++k) s[k] = std::polar(1.0 / (1.0 + k), 1.7 * k * k);
  return s;
}

double max_error(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  return (a - b).lpNorm<Eigen::Infinity>();
}

}  // namespace

TEST_CASE("transform recovers amplitudes and drops modes above the cutoff") {
  const int n = 32;
  const rom::BurgersSolver solver({n, 0.1, 0.01});
  REQUIRE(solver.cutoff() == 10);
  const Eigen::ArrayXd x = grid(n);
  const Eigen::VectorXd kept = 0.5 + 2.0 * (3.0 * x).cos() - (10.0 * x).sin();
  const Eigen::VectorXd u = kept.array() + (11.0 * x).cos();

  const auto s = solver.to_spectrum(u);
  REQUIRE(std::abs(s[0] - 0.5) < 1e-14);
  REQUIRE(std::abs(s[3] - 1.0) < 1e-14);
  REQUIRE(std::abs(s[10] - std::complex<double>(0.0, 0.5)) < 1e-14);
  REQUIRE(max_error(solver.to_grid(s), kept) < 1e-14);
}

TEST_CASE("nonlinear term equals the direct convolution sum") {
  // Sizes that are and are not multiples of 3 and 4, which take different
  // paths in the transform and put the cutoff at its tightest.
  for (const int n : {30, 32, 34, 96}) {
    const rom::BurgersSolver solver({n, 0.1, 0.01});
    const int cutoff = solver.cutoff();
    const auto s = full_band_spectrum(solver, n);
    const auto mode = [&](int k) { return k >= 0 ? s[k] : std::conj(s[-k]); };

    const auto actual = solver.nonlinear_term(s);
    for (int k = 0; k < actual.size(); ++k) {
      std::complex<double> expected = 0.0;
      if (k <= cutoff) {
        for (int p = k - cutoff; p <= cutoff; ++p) expected += mode(p) * mode(k - p);
        expected *= std::complex<double>(0.0, -0.5 * k);
      }
      REQUIRE(std::abs(actual[k] - expected) < 1e-13);
    }
  }
}

TEST_CASE("diffusion is exact for any time step") {
  const int n = 32;
  // So small that the quadratic term is below round-off of the linear one.
  const double amplitude = 1e-18;
  rom::BurgersSolver solver({n, 0.1, 5.0});
  const Eigen::VectorXd shape = (3.0 * grid(n)).sin();
  solver.set_state(amplitude * shape);
  solver.advance(2);
  const double decay = std::exp(-0.1 * 9.0 * 10.0);
  REQUIRE(max_error(solver.state() / amplitude, decay * shape) < 1e-14);
}

TEST_CASE("time stepping converges at fourth order") {
  const int n = 64;
  const Eigen::VectorXd u0 = 0.4 + grid(n).sin();
  const auto solve = [&](int steps) {
    rom::BurgersSolver solver({n, 0.1, 1.0 / steps});
    solver.set_state(u0);
    solver.advance(steps);
    return solver.state();
  };
  const Eigen::VectorXd coarse = solve(20), medium = solve(40), fine = solve(80);
  const double order = std::log2(max_error(coarse, medium) / max_error(medium, fine));
  REQUIRE(order > 3.8);
  REQUIRE(order < 4.2);
}

TEST_CASE("the state can be read on a finer and a coarser grid") {
  rom::BurgersSolver solver({32, 0.1, 0.01});
  const auto field = [](int points) -> Eigen::VectorXd {
    const Eigen::ArrayXd x = grid(points);
    return 0.5 + 2.0 * (3.0 * x).cos() - (10.0 * x).sin();
  };
  solver.set_state(field(32));
  for (const int points : {22, 32, 48, 256}) REQUIRE(max_error(solver.state(points), field(points)) < 1e-13);
  // Mode 10 needs more than 20 points.
  REQUIRE_THROWS_AS(solver.state(20), std::invalid_argument);
  REQUIRE_THROWS_AS(solver.state(33), std::invalid_argument);
}

TEST_CASE("invalid input is refused") {
  REQUIRE_THROWS_AS(rom::BurgersSolver({33, 0.1, 0.01}), std::invalid_argument);
  REQUIRE_THROWS_AS(rom::BurgersSolver({32, 0.0, 0.01}), std::invalid_argument);
  REQUIRE_THROWS_AS(rom::BurgersSolver({32, 0.1, -1.0}), std::invalid_argument);
  REQUIRE_THROWS_AS(rom::BurgersSolver({32, std::nan(""), 0.01}), std::invalid_argument);
  rom::BurgersSolver solver({32, 0.1, 0.01});
  REQUIRE_THROWS_AS(solver.set_state(Eigen::VectorXd::Zero(16)), std::invalid_argument);
}

TEST_CASE("a diverged solution is an error, not a result") {
  rom::BurgersSolver solver({64, 1e-6, 10.0});
  solver.set_state(100.0 * grid(64).sin());
  REQUIRE_THROWS_AS(solver.advance(50), std::runtime_error);
}
