#include "rom/reduced_model.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rom {

ReducedModel::ReducedModel(Eigen::ArrayXd rates, RowMatrix quadratic)
    : rates_(std::move(rates)), quadratic_(std::move(quadratic)) {
  const Eigen::Index r = rates_.size();
  if (r < 1 || quadratic_.rows() != r || quadratic_.cols() != r * (r + 1) / 2)
    throw std::invalid_argument("reduced operators have inconsistent sizes");
  pairs_.resize(quadratic_.cols());
}

void ReducedModel::convection(const Eigen::ArrayXd& a, Eigen::ArrayXd& result) {
  Eigen::Index start = 0;
  for (Eigen::Index j = 0; j < a.size(); ++j) {
    const Eigen::Index count = a.size() - j;
    pairs_.segment(start, count) = a[j] * a.tail(count).matrix();
    start += count;
  }
  result.matrix().noalias() = quadratic_ * pairs_;
}

RowMatrix solve_reduced(ReducedModel& model, const Eigen::ArrayXd& initial,
                        const Eigen::ArrayXd& decay, double dt,
                        int steps_per_save, int saves) {
  if (initial.size() != model.rank() || decay.size() != model.rank())
    throw std::invalid_argument("state or decay has the wrong rank");
  if (!(decay >= 0.0).all() || !(dt > 0.0))
    throw std::invalid_argument("decay must not be negative and dt must be positive");
  if (steps_per_save < 1 || saves < 1) throw std::invalid_argument("step counts must be positive");

  const Eigen::ArrayXd half = (-0.5 * dt * decay).exp();
  const Eigen::ArrayXd full = half.square();
  Eigen::ArrayXd a = initial, stage(a.size());
  Eigen::ArrayXd k1(a.size()), k2(a.size()), k3(a.size()), k4(a.size());

  RowMatrix states = RowMatrix::Constant(saves + 1, a.size(), std::numeric_limits<double>::quiet_NaN());
  states.row(0) = a.matrix().transpose();
  for (int i = 1; i <= saves; ++i) {
    for (int step = 0; step < steps_per_save; ++step) {
      model.convection(a, k1);
      stage = half * (a + 0.5 * dt * k1);
      model.convection(stage, k2);
      stage = half * a + 0.5 * dt * k2;
      model.convection(stage, k3);
      stage = full * a + dt * half * k3;
      model.convection(stage, k4);
      a = full * a + dt / 6.0 * (full * k1 + 2.0 * half * (k2 + k3) + k4);
    }
    if (!a.allFinite()) break;
    states.row(i) = a.matrix().transpose();
  }
  return states;
}

}  // namespace rom
