#include "rom/reduced_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rom {

namespace {

// One step of the scheme, with the factors of one decay and step size.
class Stepper {
 public:
  Stepper(const Eigen::ArrayXd& decay, double dt)
      : dt_(dt), half_((-0.5 * dt * decay).exp()), full_(half_.square()),
        stage_(decay.size()), k1_(decay.size()), k2_(decay.size()), k3_(decay.size()), k4_(decay.size()) {}

  void advance(ReducedModel& model, Eigen::ArrayXd& a) {
    model.convection(a, k1_);
    stage_ = half_ * (a + 0.5 * dt_ * k1_);
    model.convection(stage_, k2_);
    stage_ = half_ * a + 0.5 * dt_ * k2_;
    model.convection(stage_, k3_);
    stage_ = full_ * a + dt_ * half_ * k3_;
    model.convection(stage_, k4_);
    a = full_ * a + dt_ / 6.0 * (full_ * k1_ + 2.0 * half_ * (k2_ + k3_) + k4_);
  }

 private:
  double dt_;
  Eigen::ArrayXd half_, full_, stage_, k1_, k2_, k3_, k4_;
};

}  // namespace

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

  Stepper stepper(decay, dt);
  Eigen::ArrayXd a = initial;

  RowMatrix states = RowMatrix::Constant(saves + 1, a.size(), std::numeric_limits<double>::quiet_NaN());
  states.row(0) = a.matrix().transpose();
  for (int i = 1; i <= saves; ++i) {
    for (int step = 0; step < steps_per_save; ++step) stepper.advance(model, a);
    if (!a.allFinite()) break;
    states.row(i) = a.matrix().transpose();
  }
  return states;
}

double steepness(const Eigen::ArrayXd& rates, const Eigen::ArrayXd& a) {
  const Eigen::ArrayXd slope = rates * a.square();
  const double first = slope.sum();
  // A constant field is as smooth as a field can be.
  return first > 0.0 ? (rates * slope).sum() / first : 0.0;
}

LocalRun solve_local(LocalModels& local, const std::vector<Eigen::ArrayXd>& initial, double value,
                     double nu, double dt, int steps_per_save, int saves) {
  const int groups = static_cast<int>(local.models.size());
  if (groups < 1 || initial.size() != local.models.size() || local.transfer.size() != local.models.size() ||
      local.limits.size() + 1 != local.models.size())
    throw std::invalid_argument("need one state, one row of transfers and one limit less per model");
  if (!std::is_sorted(local.limits.begin(), local.limits.end()))
    throw std::invalid_argument("limits must not decrease");
  if (!(nu >= 0.0) || !(dt > 0.0) || !(local.margin >= 0.0 && local.margin < 1.0))
    throw std::invalid_argument("nu, dt or margin is out of range");
  if (steps_per_save < 1 || saves < 1) throw std::invalid_argument("step counts must be positive");

  Eigen::Index largest = 0;
  std::vector<Stepper> steppers;
  for (int g = 0; g < groups; ++g) {
    const auto& model = local.models[g];
    if (initial[g].size() != model.rank() || static_cast<int>(local.transfer[g].size()) != groups)
      throw std::invalid_argument("state or transfers do not fit the models");
    for (int to = 0; to < groups; ++to)
      if (local.transfer[g][to].rows() != local.models[to].rank() || local.transfer[g][to].cols() != model.rank())
        throw std::invalid_argument("a transfer has the wrong size");
    steppers.emplace_back(nu * model.rates(), dt);
    largest = std::max(largest, model.rank());
  }

  const auto above = [&](double measured) {
    int g = 0;
    while (g < groups - 1 && measured > local.limits[g]) ++g;
    return g;
  };
  int group = above(value);
  Eigen::ArrayXd a = initial[group];

  LocalRun run{RowMatrix::Zero(saves + 1, largest), std::vector<int>(saves + 1, group)};
  run.states.row(0).head(a.size()) = a.matrix().transpose();
  for (int i = 1; i <= saves; ++i) {
    if (groups > 1) {
      value = steepness(local.models[group].rates(), a);
      int next = std::max(group, above(value));
      while (next > 0 && value < local.limits[next - 1] * (1.0 - local.margin)) --next;
      if (next != group) {
        a = (local.transfer[group][next] * a.matrix()).eval().array();
        group = next;
      }
    }
    for (int step = 0; step < steps_per_save; ++step) steppers[group].advance(local.models[group], a);
    if (!a.allFinite()) {
      run.states.bottomRows(saves + 1 - i).setConstant(std::numeric_limits<double>::quiet_NaN());
      std::fill(run.group.begin() + i, run.group.end(), group);
      break;
    }
    run.states.row(i).head(a.size()) = a.matrix().transpose();
    run.group[i] = group;
  }
  return run;
}

}  // namespace rom
