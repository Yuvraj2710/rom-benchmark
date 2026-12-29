#include "rom/corrected_solver.hpp"

#include <complex>
#include <stdexcept>
#include <utility>

namespace rom {

namespace {

constexpr int kept = CorrectionFilters::kept;
constexpr int total = CorrectionFilters::total;

// Puts wavenumbers from the given one onwards into a spectrum of the finer grid.
CorrectionFilters::Spectrum padded(const CorrectionFilters::Spectrum& part, int from) {
  CorrectionFilters::Spectrum s = CorrectionFilters::Spectrum::Zero(CorrectedSolver::product_points / 2 + 1);
  s.segment(from, part.size()) = part;
  return s;
}

}  // namespace

CorrectionFilters CorrectionFilters::from_row(const Eigen::VectorXd& row) {
  if (row.size() != row_size()) throw std::invalid_argument("the filters have the wrong size");
  Spectrum all(row.size() / 2);
  for (Eigen::Index i = 0; i < all.size(); ++i) all[i] = {row[2 * i], row[2 * i + 1]};
  return {all.segment(0, kept), all.segment(kept, kept), all.segment(2 * kept, total - kept),
          all.segment(kept + total, kept)};
}

CorrectedSolver::CorrectedSolver(double viscosity, double dt, CorrectionFilters filters)
    : solver_({solver_points, viscosity, dt}),
      transform_({product_points, viscosity, dt}),
      filters_(std::move(filters)) {
  if (filters_.first.size() != kept || filters_.second.size() != kept || filters_.low.size() != kept ||
      filters_.high.size() != total - kept)
    throw std::invalid_argument("the filters have the wrong size");
  // The mean must stay out of the products and must not change.
  filters_.first[0] = filters_.second[0] = filters_.low[0] = 0.0;
  square_ = (filters_.first == filters_.second).all();
  flux_derivative_ = std::complex<double>(0.0, -0.5) *
                     Eigen::ArrayXd::LinSpaced(kept, 0.0, kept - 1.0).cast<std::complex<double>>();
}

CorrectedSolver::Correction CorrectedSolver::correction(const Spectrum& state) const {
  const auto on_grid = [&](const Spectrum& s, int from) -> Eigen::ArrayXd {
    return transform_.to_grid(padded(s, from)).array();
  };
  // The solver's own transform cuts products at wavenumber 42, too early here.
  const auto to_modes = [&](const Eigen::ArrayXd& u) { return transform_.to_full_spectrum(u.matrix()); };

  const Eigen::ArrayXd a = on_grid(filters_.first * state.head(kept), 0);
  const Eigen::ArrayXd b = square_ ? a : on_grid(filters_.second * state.head(kept), 0);
  const Spectrum product = to_modes(a * b);
  Correction result;
  result.high = filters_.high * product.segment(kept, total - kept);

  // The square of the whole field minus that of the kept part. The mean only
  // moves the added part along, which no kept wavenumber feels.
  Spectrum waves = state.head(kept);
  waves[0] = 0.0;
  const Eigen::ArrayXd low = on_grid(waves, 0), high = on_grid(result.high, kept);
  result.change = filters_.low * flux_derivative_ * to_modes(high * (2.0 * low + high)).head(kept);
  return result;
}

RowMatrix CorrectedSolver::solve(const Eigen::VectorXd& initial, int steps, int output_points) {
  if (output_points % 2 != 0 || output_points / 2 < total)
    throw std::invalid_argument("the output grid must be even and hold every wavenumber");
  const BurgersSolver output({output_points, 1.0, 1.0});
  Spectrum whole = Spectrum::Zero(output_points / 2 + 1);
  RowMatrix fields(steps + 1, output_points);

  solver_.set_state(initial);
  whole.head(kept) = solver_.spectrum().head(kept);
  fields.row(0) = output.to_grid(whole).transpose();
  // Half of the change before the first step and half at every output makes the
  // splitting symmetric, and still needs only one correction per step.
  solver_.add(0.5 * correction(solver_.spectrum()).change);
  for (int i = 1; i <= steps; ++i) {
    solver_.advance(1);
    const Correction c = correction(solver_.spectrum());
    whole.head(kept) = solver_.spectrum().head(kept) + 0.5 * c.change;
    whole.segment(kept, total - kept) = c.high;
    fields.row(i) = output.to_grid(whole).transpose();
    solver_.add(c.change);
  }
  if (!fields.allFinite()) throw std::runtime_error("the corrected solution is not finite");
  return fields;
}

}  // namespace rom
