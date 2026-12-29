#pragma once

#include <Eigen/Core>
#include <complex>
#include <functional>
#include <unsupported/Eigen/FFT>

namespace rom {

// Two-dimensional incompressible flow past a cylinder. Lengths are in
// diameters and velocities in units of the free stream, which points in the
// direction of angle zero.
struct CylinderConfig {
  int angles;           // even number of points around the cylinder
  int rings;            // from the wall to the outer radius, equally spaced in log(r)
  double outer_radius;
  double sponge_start;  // vorticity is damped beyond this radius
  double reynolds;
  double dt;
};

struct CylinderForces {
  double drag, lift;  // coefficients, with the diameter as reference length
};

// Vorticity and streamfunction, Fourier in the angle, fourth-order differences
// in log(r), second-order backward differences in time.
// docs/cylinder_solver.md explains the choice.
class CylinderSolver {
 public:
  static constexpr double wall_radius = 0.5;

  // One column per ring. Rows are angles 2 pi i / angles.
  using Field = Eigen::ArrayXXd;
  // The same with rows for the wavenumbers 0 .. angles / 2. Row 0 is the mean.
  using Modes = Eigen::ArrayXXcd;
  // A given production of vorticity at some time, only used in tests.
  using Source = std::function<Field(double)>;

  explicit CylinderSolver(const CylinderConfig& config);

  // Starts at time zero from a vorticity field, truncated to the kept modes.
  void set_vorticity(const Field& vorticity);
  void set_source(Source source) { source_ = std::move(source); }

  // Throws std::runtime_error if the solution stops being finite.
  void advance(int steps);

  double time() const { return time_; }
  int cutoff() const { return cutoff_; }
  const Eigen::ArrayXd& radii() const { return radii_; }
  Field vorticity() const { return to_grid(vorticity_); }
  Field streamfunction() const { return to_grid(streamfunction_); }

  // From the vorticity and its normal derivative at the wall, which gives the pressure.
  CylinderForces forces() const;
  // From the rear of the cylinder to the point on the axis where the flow turns
  // downstream again. Zero if there is no backflow behind the cylinder.
  double wake_length() const;

 private:
  // One tridiagonal system in the radius per wavenumber, already factorised.
  struct Tridiagonal {
    Eigen::ArrayXXd lower, diagonal, upper;
    Tridiagonal(Eigen::Index modes, Eigen::Index rings);
    void factorise();
    void solve(Modes& values) const;
  };
  // Implicit diffusion for one weight of the new time level, and the response
  // to vorticity at the wall that is needed for the conditions there.
  struct Diffusion {
    Tridiagonal matrix;
    Modes response;
    Eigen::ArrayXcd wall;
  };

  Diffusion diffusion(double weight) const;
  Modes poisson(const Modes& vorticity, double stream) const;
  Eigen::ArrayXcd wall_condition(const Modes& vorticity, const Modes& streamfunction) const;
  Modes explicit_terms() const;
  Modes averaged(const Modes& g) const;
  Eigen::ArrayXcd wall_derivative(const Modes& f) const;
  Modes radial_derivative(const Modes& f) const;
  Field to_grid(const Modes& modes) const;
  Modes to_modes(const Field& field) const;
  void step();

  CylinderConfig config_;
  double spacing_;  // of log(r)
  int cutoff_;      // the largest wavenumber kept
  Eigen::ArrayXd radii_, wavenumbers_, damping_;
  Tridiagonal laplace_;
  Diffusion first_, later_;
  Modes vorticity_, streamfunction_, previous_vorticity_, previous_terms_;
  Source source_;
  bool started_ = false;
  double time_ = 0.0;
  // Eigen's FFT caches its plans, so a solver must not be shared between threads.
  mutable Eigen::FFT<double> fft_;
};

}  // namespace rom
