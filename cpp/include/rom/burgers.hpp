#pragma once

#include <Eigen/Core>
#include <complex>
#include <unsupported/Eigen/FFT>

namespace rom {

// u_t + (u^2 / 2)_x = nu u_xx on the periodic domain [0, 2 pi).
struct BurgersConfig {
  int points;        // even number of grid points, x_j = 2 pi j / points
  double viscosity;  // nu
  double dt;
};

// Fourier pseudo-spectral in space, integrating-factor RK4 in time.
// docs/solver.md explains the choice.
class BurgersSolver {
 public:
  // Coefficients of exp(i k x) for k = 0 .. points / 2, scaled so that
  // spectrum[0] is the mean. Negative k follow from u being real.
  using Spectrum = Eigen::ArrayXcd;

  explicit BurgersSolver(const BurgersConfig& config);

  // The largest wavenumber kept. Products of kept modes can only alias onto
  // modes above it, so the truncated nonlinear term is exact.
  int cutoff() const { return cutoff_; }

  // Projects u onto the kept modes and makes it the current state.
  void set_state(const Eigen::VectorXd& u);
  Eigen::VectorXd state() const { return to_grid(spectrum_); }

  // The state on another grid, by trigonometric interpolation. The grid must
  // be fine enough to hold every kept mode.
  Eigen::VectorXd state(int points) const;

  const Spectrum& spectrum() const { return spectrum_; }

  // Adds to wavenumbers 0 .. change.size() - 1. Those above the cutoff are not kept.
  void add(const Spectrum& change);

  // Throws std::runtime_error if the solution stops being finite.
  void advance(int steps);

  // Transform with every mode above the cutoff removed.
  Spectrum to_spectrum(const Eigen::VectorXd& u) const;
  // The same with every mode the grid holds.
  Spectrum to_full_spectrum(const Eigen::VectorXd& u) const;
  Eigen::VectorXd to_grid(const Spectrum& spectrum) const;

  // -(u^2 / 2)_x, truncated to the kept modes.
  Spectrum nonlinear_term(const Spectrum& spectrum) const;

 private:
  void step();

  int points_;
  int cutoff_;
  double dt_;
  Eigen::ArrayXd half_decay_;  // exp(-nu k^2 dt / 2)
  Eigen::ArrayXd full_decay_;
  Spectrum flux_derivative_;  // -i k / 2, and zero above the cutoff
  Spectrum spectrum_;
  // Eigen's FFT caches its plans, so even a transform changes it. A solver
  // must therefore not be shared between threads.
  mutable Eigen::FFT<double> fft_;
};

}  // namespace rom
