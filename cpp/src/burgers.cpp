#include "rom/burgers.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rom {

BurgersSolver::BurgersSolver(const BurgersConfig& config)
    : points_(config.points), cutoff_((config.points - 1) / 3), dt_(config.dt) {
  if (points_ < 8 || points_ % 2 != 0) throw std::invalid_argument("points must be even and >= 8");
  if (!(config.viscosity > 0.0) || !std::isfinite(config.viscosity))
    throw std::invalid_argument("viscosity must be positive");
  if (!(dt_ > 0.0) || !std::isfinite(dt_)) throw std::invalid_argument("dt must be positive");

  fft_.SetFlag(Eigen::FFT<double>::HalfSpectrum);
  const int modes = points_ / 2 + 1;
  const Eigen::ArrayXd k = Eigen::ArrayXd::LinSpaced(modes, 0.0, modes - 1.0);
  half_decay_ = (-0.5 * config.viscosity * dt_ * k.square()).exp();
  full_decay_ = half_decay_.square();
  flux_derivative_ = std::complex<double>(0.0, -0.5) * k.cast<std::complex<double>>();
  flux_derivative_.tail(modes - 1 - cutoff_).setZero();
  spectrum_ = Spectrum::Zero(modes);
}

BurgersSolver::Spectrum BurgersSolver::to_full_spectrum(const Eigen::VectorXd& u) const {
  if (u.size() != points_) throw std::invalid_argument("field has the wrong number of points");
  Spectrum spectrum(points_ / 2 + 1);
  fft_.fwd(spectrum.data(), u.data(), points_);
  spectrum /= static_cast<double>(points_);
  return spectrum;
}

BurgersSolver::Spectrum BurgersSolver::to_spectrum(const Eigen::VectorXd& u) const {
  Spectrum spectrum = to_full_spectrum(u);
  spectrum.tail(spectrum.size() - 1 - cutoff_).setZero();
  return spectrum;
}

Eigen::VectorXd BurgersSolver::to_grid(const Spectrum& spectrum) const {
  // The inverse transform divides by the number of points, which to_spectrum
  // has already done.
  const Spectrum scaled = spectrum * static_cast<double>(points_);
  Eigen::VectorXd u(points_);
  fft_.inv(u.data(), scaled.data(), points_);
  return u;
}

Eigen::VectorXd BurgersSolver::state(int points) const {
  if (points % 2 != 0 || points / 2 <= cutoff_)
    throw std::invalid_argument("the output grid must be even and hold every kept mode");
  Spectrum padded = Spectrum::Zero(points / 2 + 1);
  padded.head(cutoff_ + 1) = spectrum_.head(cutoff_ + 1) * static_cast<double>(points);
  Eigen::VectorXd u(points);
  fft_.inv(u.data(), padded.data(), points);
  return u;
}

void BurgersSolver::add(const Spectrum& change) {
  const Eigen::Index count = std::min<Eigen::Index>(change.size(), cutoff_ + 1);
  spectrum_.head(count) += change.head(count);
}

void BurgersSolver::set_state(const Eigen::VectorXd& u) { spectrum_ = to_spectrum(u); }

BurgersSolver::Spectrum BurgersSolver::nonlinear_term(const Spectrum& spectrum) const {
  return flux_derivative_ * to_spectrum(to_grid(spectrum).cwiseAbs2());
}

// Classical RK4 applied to exp(nu k^2 t) times the spectrum. Diffusion is then
// exact and puts no limit on dt.
void BurgersSolver::step() {
  const Spectrum half = half_decay_ * spectrum_;
  const Spectrum full = full_decay_ * spectrum_;
  const Spectrum k1 = nonlinear_term(spectrum_);
  const Spectrum k2 = nonlinear_term(half + 0.5 * dt_ * half_decay_ * k1);
  const Spectrum k3 = nonlinear_term(half + 0.5 * dt_ * k2);
  const Spectrum k4 = nonlinear_term(full + dt_ * half_decay_ * k3);
  spectrum_ = full + dt_ / 6.0 * (full_decay_ * k1 + 2.0 * half_decay_ * (k2 + k3) + k4);
}

void BurgersSolver::advance(int steps) {
  for (int i = 0; i < steps; ++i) step();
  if (!spectrum_.allFinite()) throw std::runtime_error("Burgers solution is not finite; reduce dt");
}

}  // namespace rom
