#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "rom/burgers.hpp"

namespace {

constexpr int points = 1024;
constexpr double viscosity = 0.01;
constexpr double dt = 5e-4;
constexpr double pi = 3.14159265358979323846;

Eigen::VectorXd field_with_mean(double mean) {
  const Eigen::ArrayXd x = Eigen::ArrayXd::LinSpaced(points, 0.0, 2.0 * pi * (points - 1) / points);
  return mean + x.sin() - 0.3 * (2.0 * x).sin() + 0.4 * (3.0 * x).cos();
}

// Mean of u^2 / 2. The grid sum equals the integral, because the square of the
// kept modes stays below the grid's sampling limit for the mean.
double energy(const Eigen::VectorXd& u) { return 0.5 * u.squaredNorm() / points; }

// Mean of nu u_x^2, from the modes (Parseval).
double dissipation(const rom::BurgersSolver& solver, const Eigen::VectorXd& u) {
  const auto s = solver.to_spectrum(u);
  double sum = 0.0;
  for (int k = 1; k < s.size(); ++k) sum += 2.0 * k * k * std::norm(s[k]);
  return viscosity * sum;
}

}  // namespace

TEST_CASE("mass stays constant to round-off") {
  for (const double mean : {0.0, 0.7}) {
    rom::BurgersSolver solver({points, viscosity, dt});
    const Eigen::VectorXd u0 = field_with_mean(mean);
    solver.set_state(u0);
    solver.advance(4000);
    // The field has size one, so this is relative to the field, not the mean.
    REQUIRE(std::abs(solver.state().mean() - u0.mean()) < 1e-14);
  }
}

TEST_CASE("the nonlinear term alone neither adds nor removes energy") {
  // The coarse grid cannot resolve this field after its shock forms. Energy
  // must be conserved there too, since it follows from dealiasing alone.
  for (const int n : {32, 1024}) {
    const rom::BurgersSolver solver({n, viscosity, dt});
    rom::BurgersSolver::Spectrum s = rom::BurgersSolver::Spectrum::Zero(n / 2 + 1);
    for (int k = 0; k <= solver.cutoff(); ++k) s[k] = std::polar(1.0 / (1.0 + k), 1.7 * k * k);
    const Eigen::VectorXd u = solver.to_grid(s);
    const Eigen::VectorXd rate = solver.to_grid(solver.nonlinear_term(s));
    REQUIRE(rate.norm() > 0.1 * u.norm());
    REQUIRE(std::abs(u.dot(rate)) < 1e-13 * u.norm() * rate.norm());
  }
}

namespace {

struct Budget {
  double lost_fraction;  // of the initial energy
  double mismatch;       // between energy lost and dissipation, relative to the loss
  bool always_decreasing;
};

Budget energy_budget(int steps, double end_time) {
  const double step = end_time / steps;
  rom::BurgersSolver solver({points, viscosity, step});
  solver.set_state(field_with_mean(0.7));
  Eigen::VectorXd u = solver.state();
  const double initial = energy(u);
  double previous = initial;
  bool decreasing = true;
  // Simpson's rule in time, with weights 1 4 2 4 ... 4 1.
  double dissipated = dissipation(solver, u);
  for (int i = 1; i <= steps; ++i) {
    solver.advance(1);
    u = solver.state();
    const double current = energy(u);
    decreasing = decreasing && current < previous;
    previous = current;
    dissipated += (i == steps ? 1.0 : (i % 2 ? 4.0 : 2.0)) * dissipation(solver, u);
  }
  dissipated *= step / 3.0;
  const double lost = initial - previous;
  return {lost / initial, std::abs(lost - dissipated) / lost, decreasing};
}

}  // namespace

TEST_CASE("energy never increases and matches the dissipation budget") {
  const Budget coarse = energy_budget(2000, 2.0);
  const Budget fine = energy_budget(4000, 2.0);
  REQUIRE(coarse.always_decreasing);
  REQUIRE(fine.always_decreasing);
  REQUIRE(fine.lost_fraction > 0.05);
  CAPTURE(coarse.mismatch, fine.mismatch);
  REQUIRE(fine.mismatch < 1e-7);
  // What is left must be time-stepping error, which falls 16 times when dt is
  // halved. An error in the equations would not shrink.
  REQUIRE(coarse.mismatch / fine.mismatch > 12.0);
}
