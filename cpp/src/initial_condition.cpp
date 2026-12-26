#include "rom/initial_condition.hpp"

#include <cmath>
#include <random>

namespace rom {

namespace {

constexpr double kPi = 3.14159265358979323846;

// The scale is measured here and not on the solver grid, so that the same field
// is solved at every resolution.
constexpr int kScalingPoints = 8192;

// The standard fixes the output of mt19937_64 and seed_seq but not of
// normal_distribution, which differs between standard libraries.
class NormalStream {
 public:
  explicit NormalStream(const FieldId& id) {
    std::seed_seq sequence{id.seed, id.split, id.index};
    engine_.seed(sequence);
  }

  // Box-Muller, one pair of independent normal numbers per call.
  Eigen::RowVector2d pair() {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
    const double angle = 2.0 * kPi * uniform();
    return {radius * std::cos(angle), radius * std::sin(angle)};
  }

 private:
  // The top 53 bits give every multiple of 2^-53 in [0, 1) equal probability.
  double uniform() { return static_cast<double>(engine_() >> 11) * 0x1.0p-53; }

  std::mt19937_64 engine_;
};

Eigen::VectorXd evaluate(const Eigen::Matrix<double, kInitialModes, 2>& coefficients, int points) {
  Eigen::VectorXd u(points);
  for (int j = 0; j < points; ++j) {
    const double x = 2.0 * kPi * j / points;
    double sum = 0.0;
    for (int k = 1; k <= kInitialModes; ++k)
      sum += coefficients(k - 1, 0) * std::cos(k * x) + coefficients(k - 1, 1) * std::sin(k * x);
    u[j] = sum;
  }
  return u;
}

}  // namespace

double mode_deviation(int k) { return std::exp(-0.5 * (k / 3.0) * (k / 3.0)); }

Eigen::Matrix<double, kInitialModes, 2> random_coefficients(const FieldId& id) {
  NormalStream stream(id);
  Eigen::Matrix<double, kInitialModes, 2> coefficients;
  for (int k = 1; k <= kInitialModes; ++k) coefficients.row(k - 1) = mode_deviation(k) * stream.pair();
  return coefficients;
}

Eigen::VectorXd random_initial_condition(const FieldId& id, int points) {
  const auto coefficients = random_coefficients(id);
  const double largest = evaluate(coefficients, kScalingPoints).lpNorm<Eigen::Infinity>();
  return evaluate(coefficients, points) / largest;
}

}  // namespace rom
