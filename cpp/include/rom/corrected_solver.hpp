#pragma once

#include "rom/burgers.hpp"
#include "rom/npy.hpp"

namespace rom {

// The solver with 96 points and a term for the wavenumbers that its grid cannot
// hold. docs/learned_correction.md describes the model and where the filters
// come from. Here they are given numbers, one per wavenumber.
struct CorrectionFilters {
  using Spectrum = BurgersSolver::Spectrum;

  static constexpr int kept = 32;   // wavenumbers 0 .. 31 of the solver
  static constexpr int total = 64;  // with those that the correction adds

  Spectrum first, second;  // of the two factors, size kept
  Spectrum high;           // of their product, size total - kept, from wavenumber kept
  Spectrum low;            // of the effect on the solver, size kept, with the time step

  // From one row with real and imaginary parts next to each other, in the order above.
  static CorrectionFilters from_row(const Eigen::VectorXd& row);
  static constexpr int row_size() { return 2 * (3 * kept + total - kept); }
};

class CorrectedSolver {
 public:
  using Spectrum = BurgersSolver::Spectrum;

  static constexpr int solver_points = 96;
  // Only the square of the added part has aliasing here, from its largest
  // wavenumbers. Avoiding it would take 160 points and change the errors little.
  static constexpr int product_points = 128;

  // One step per saved time, because the filters belong to one time step.
  CorrectedSolver(double viscosity, double dt, CorrectionFilters filters);

  // Row i of the result is the field after i steps, on a grid of output_points.
  RowMatrix solve(const Eigen::VectorXd& initial, int steps, int output_points);

  struct Correction {
    Spectrum high;    // wavenumbers kept .. total - 1
    Spectrum change;  // of wavenumbers 0 .. kept - 1 in one step
  };
  // Takes at least the kept wavenumbers of a state.
  Correction correction(const Spectrum& state) const;

 private:
  Spectrum filtered(const Spectrum& filter, const Spectrum& state) const;

  BurgersSolver solver_;
  BurgersSolver transform_;  // used only for its transforms on the finer grid
  CorrectionFilters filters_;
  bool square_;  // both factors are equal, so one transform is enough
  Spectrum flux_derivative_;
};

}  // namespace rom
