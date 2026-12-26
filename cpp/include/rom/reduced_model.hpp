#pragma once

#include <Eigen/Core>

#include "rom/npy.hpp"

namespace rom {

// da/dt = -nu rates * a + quadratic * pairs(a), where pairs(a) lists a_j a_k
// for j <= k. docs/pod_galerkin.md derives it.
class ReducedModel {
 public:
  ReducedModel(Eigen::ArrayXd rates, RowMatrix quadratic);

  Eigen::Index rank() const { return rates_.size(); }
  const Eigen::ArrayXd& rates() const { return rates_; }
  void convection(const Eigen::ArrayXd& a, Eigen::ArrayXd& result);

 private:
  Eigen::ArrayXd rates_;
  RowMatrix quadratic_;
  Eigen::VectorXd pairs_;  // reused, so that a step does not allocate
};

// Integrates the model with the scheme of BurgersSolver: diffusion exactly,
// convection with RK4. Row i of the result is the state after i saves.
// A state that stops being finite fills the remaining rows with NaN. Such a
// failure is a result of the method, so it is reported and not thrown.
RowMatrix solve_reduced(ReducedModel& model, const Eigen::ArrayXd& initial, double nu, double dt,
                        int steps_per_save, int saves);

}  // namespace rom
