#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "rom/corrected_solver.hpp"

namespace {

using Spectrum = rom::BurgersSolver::Spectrum;
using rom::CorrectedSolver;
using rom::CorrectionFilters;

constexpr int kept = CorrectionFilters::kept, total = CorrectionFilters::total;
constexpr double dt = 0.02, nu = 0.05;

Eigen::VectorXd field(int points, double shift = 0.0) {
  const double pi = 3.14159265358979323846;
  const Eigen::ArrayXd x = Eigen::ArrayXd::LinSpaced(points, 0.0, 2.0 * pi * (points - 1) / points) - shift;
  return 0.2 + x.sin() + 0.5 * (2.0 * x + 1.0).cos();
}

// Different values everywhere, so that a mix-up of filters or wavenumbers shows.
CorrectionFilters some_filters() {
  Eigen::VectorXd row(CorrectionFilters::row_size());
  for (Eigen::Index i = 0; i < row.size(); ++i) row[i] = std::cos(1.3 * i * i);
  CorrectionFilters f = CorrectionFilters::from_row(row);
  f.high *= 0.01;
  f.low *= dt;
  return f;
}

Spectrum full_band() {
  Spectrum s(kept);
  s[0] = 0.4;
  for (int k = 1; k < kept; ++k) s[k] = std::polar(1.0 / k, 1.7 * k * k);
  return s;
}

}  // namespace

TEST_CASE("correction equals the direct sums over wavenumbers") {
  const CorrectionFilters f = some_filters();
  const Spectrum p = full_band();
  const auto c = CorrectedSolver(nu, dt, f).correction(p);

  // A coefficient at any wavenumber. Negative ones follow from real fields.
  const auto at = [](const Spectrum& s, int from, int k) -> std::complex<double> {
    const int i = std::abs(k) - from;
    if (i < 0 || i >= s.size() || k == 0) return 0.0;
    return k > 0 ? s[i] : std::conj(s[i]);
  };
  const Spectrum a = f.first * p, b = f.second * p;
  for (int k = kept; k < total; ++k) {
    std::complex<double> sum = 0.0;
    for (int m = -total; m <= total; ++m) sum += at(a, 0, m) * at(b, 0, k - m);
    REQUIRE(std::abs(c.high[k - kept] - f.high[k - kept] * sum) < 1e-13);
  }
  for (int k = 0; k < kept; ++k) {
    std::complex<double> sum = 0.0;
    for (int m = -2 * total; m <= 2 * total; ++m)
      sum += at(c.high, kept, m) * (2.0 * at(p, 0, k - m) + at(c.high, kept, k - m));
    // The only aliasing on 128 points: sums of two added wavenumbers above 96.
    for (int m = kept; m < total; ++m) sum += at(c.high, kept, -m) * at(c.high, kept, k - 128 + m);
    const std::complex<double> expected = k ? f.low[k] * std::complex<double>(0.0, -0.5 * k) * sum : 0.0;
    REQUIRE(std::abs(c.change[k] - expected) < 1e-13);
  }
}

TEST_CASE("equal factors give the same result with one transform less") {
  CorrectionFilters f = some_filters();
  f.second = f.first;
  const auto square = CorrectedSolver(nu, dt, f).correction(full_band());
  // A sign that cancels in the filter of the product takes the general path.
  f.second = -f.second;
  f.high = -f.high;
  const auto general = CorrectedSolver(nu, dt, f).correction(full_band());
  REQUIRE((square.high - general.high).abs().maxCoeff() < 1e-15);
  REQUIRE((square.change - general.change).abs().maxCoeff() < 1e-15);
}

TEST_CASE("without filters the corrected solver is the coarse solver") {
  const Spectrum zero = Spectrum::Zero(kept);
  CorrectedSolver corrected(nu, dt, {zero, zero, Spectrum::Zero(total - kept), zero});
  const rom::RowMatrix fields = corrected.solve(field(96), 50, 256);
  rom::BurgersSolver plain({96, nu, dt});
  plain.set_state(field(96));
  plain.advance(50);
  REQUIRE((fields.row(50).transpose() - plain.state(256)).lpNorm<Eigen::Infinity>() < 1e-14);
}

TEST_CASE("corrected solver conserves the mean and follows a shift") {
  const CorrectionFilters f = some_filters();
  const rom::RowMatrix fields = CorrectedSolver(nu, dt, f).solve(field(96), 20, 128);
  REQUIRE((fields.rowwise().mean().array() - 0.2).abs().maxCoeff() < 1e-14);
  // A multiple of the grid spacing of the products, for which aliasing does no harm.
  const double shift = 5 * 2.0 * 3.14159265358979323846 / 128;
  const rom::RowMatrix moved = CorrectedSolver(nu, dt, f).solve(field(96, shift), 20, 128);
  const rom::BurgersSolver transform({128, 1.0, 1.0});
  const Spectrum a = transform.to_full_spectrum(fields.row(20).transpose());
  const Spectrum b = transform.to_full_spectrum(moved.row(20).transpose());
  for (int k = 0; k < total; ++k) REQUIRE(std::abs(a[k] * std::polar(1.0, -k * shift) - b[k]) < 1e-13);
}

TEST_CASE("corrected solver refuses wrong sizes") {
  REQUIRE_THROWS_AS(CorrectionFilters::from_row(Eigen::VectorXd::Zero(10)), std::invalid_argument);
  CorrectionFilters f = some_filters();
  REQUIRE_THROWS_AS(CorrectedSolver(nu, dt, f).solve(field(96), 1, 96), std::invalid_argument);
  f.low.conservativeResize(3);
  REQUIRE_THROWS_AS(CorrectedSolver(nu, dt, f), std::invalid_argument);
}
