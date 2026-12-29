#pragma once

#include <Eigen/Core>
#include <vector>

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

// Integrates da/dt = -decay * a + convection(a) with the scheme of
// BurgersSolver: the linear part exactly, convection with RK4. The decay is
// nu * rates, plus the damping of a stabilization if there is one.
// Row i of the result is the state after i saves.
// A state that stops being finite fills the remaining rows with NaN. Such a
// failure is a result of the method, so it is reported and not thrown.
RowMatrix solve_reduced(ReducedModel& model, const Eigen::ArrayXd& initial,
                        const Eigen::ArrayXd& decay, double dt,
                        int steps_per_save, int saves);

// Several reduced models, ordered from smooth to steep fields.
// docs/local_bases.md explains how the model moves between them.
struct LocalModels {
  std::vector<ReducedModel> models;
  // transfer[from][to] projects a state from one basis onto another.
  std::vector<std::vector<RowMatrix>> transfer;
  std::vector<double> limits;  // steepness between neighbouring groups
  double margin;               // relative distance below a limit before going back
};

// Mean square of the second derivative over that of the first.
double steepness(const Eigen::ArrayXd& rates, const Eigen::ArrayXd& a);

struct LocalRun {
  RowMatrix states;        // one row per saved time, padded with zeros
  std::vector<int> group;  // the basis that each row belongs to
};

// The scheme of solve_reduced with a check of the steepness at every saved
// time. value is the steepness of the initial field and decides where the run
// starts. initial[g] is that field in basis g.
LocalRun solve_local(LocalModels& local, const std::vector<Eigen::ArrayXd>& initial, double value,
                     double nu, double dt, int steps_per_save, int saves);

}  // namespace rom
