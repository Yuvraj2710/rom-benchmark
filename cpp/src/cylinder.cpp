#include "rom/cylinder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace rom {

namespace {

constexpr double pi = 3.14159265358979323846;
constexpr std::complex<double> imaginary(0.0, 1.0);
constexpr double sponge_strength = 2.0;

const CylinderConfig& checked(const CylinderConfig& c) {
  if (c.angles < 8 || c.angles % 2 != 0) throw std::invalid_argument("angles must be even and at least 8");
  if (c.rings < 5) throw std::invalid_argument("at least five rings are needed");
  if (!(c.outer_radius > CylinderSolver::wall_radius))
    throw std::invalid_argument("the outer radius must exceed that of the cylinder");
  if (!(c.reynolds > 0.0) || !(c.dt > 0.0))
    throw std::invalid_argument("the Reynolds number and dt must be positive");
  return c;
}

// Products of modes up to a third of the angles alias only onto modes that are
// removed. Mode m also changes like exp(-m log(r)) at the wall. If the rings do
// not resolve this, the condition at the wall fails and the solution blows up at
// any time step. This happens from about m spacing = 3 on.
int largest_mode(int angles, double spacing) {
  return std::min((angles - 1) / 3, static_cast<int>(2.5 / spacing));
}

// Rises smoothly from zero, because a sudden start would reflect waves.
Eigen::ArrayXd sponge(const Eigen::ArrayXd& radii, double start) {
  const double outer = radii[radii.size() - 1];
  if (start >= outer) return Eigen::ArrayXd::Zero(radii.size());
  return sponge_strength * ((radii - start) / (outer - start)).max(0.0).square();
}

}  // namespace

CylinderSolver::Tridiagonal::Tridiagonal(Eigen::Index modes, Eigen::Index rings)
    : lower(Eigen::ArrayXXd::Zero(modes, rings)), diagonal(lower), upper(lower) {}

void CylinderSolver::Tridiagonal::factorise() {
  for (Eigen::Index j = 1; j < diagonal.cols(); ++j) {
    lower.col(j) /= diagonal.col(j - 1);
    diagonal.col(j) -= lower.col(j) * upper.col(j - 1);
  }
  diagonal = diagonal.inverse().eval();
}

void CylinderSolver::Tridiagonal::solve(Modes& values) const {
  const Eigen::Index last = values.cols() - 1;
  for (Eigen::Index j = 1; j <= last; ++j) values.col(j) -= lower.col(j) * values.col(j - 1);
  values.col(last) *= diagonal.col(last);
  for (Eigen::Index j = last - 1; j >= 0; --j)
    values.col(j) = (values.col(j) - upper.col(j) * values.col(j + 1)) * diagonal.col(j);
}

CylinderSolver::CylinderSolver(const CylinderConfig& config)
    : config_(checked(config)),
      spacing_(std::log(config.outer_radius / wall_radius) / (config.rings - 1)),
      cutoff_(largest_mode(config.angles, spacing_)),
      radii_(wall_radius * (Eigen::ArrayXd::LinSpaced(config.rings, 0.0, config.rings - 1.0) * spacing_).exp()),
      wavenumbers_(Eigen::ArrayXd::LinSpaced(config.angles / 2 + 1, 0.0, config.angles / 2.0)),
      damping_(sponge(radii_, config.sponge_start)),
      laplace_(wavenumbers_.size(), config.rings),
      first_{{0, 0}, {}, {}},
      later_{{0, 0}, {}, {}} {
  fft_.SetFlag(Eigen::FFT<double>::HalfSpectrum);
  const double part = spacing_ * spacing_ / 12.0;
  const int last = config_.rings - 1;
  const Eigen::ArrayXd squares = wavenumbers_.square();
  for (int j = 1; j <= last; ++j) {
    laplace_.lower.col(j) = laplace_.upper.col(j) = 1.0 - part * squares;
    laplace_.diagonal.col(j) = -2.0 - 10.0 * part * squares;
  }
  laplace_.diagonal.col(0) = 1.0;
  // Outside the grid the flow has no vorticity, so mode m of the disturbance
  // falls like r^-m. This gives the point beyond the last ring.
  laplace_.diagonal.col(last) += laplace_.upper.col(last) * (-spacing_ * wavenumbers_).exp();
  laplace_.upper.col(last) = 0.0;
  laplace_.factorise();
  first_ = diffusion(1.0 / config_.dt);
  later_ = diffusion(1.5 / config_.dt);
  set_vorticity(Field::Zero(config_.angles, config_.rings));
}

// Both equations in the radius have the form y'' = f y + g in log(r). With the
// weights 1, 10, 1 of the right-hand side (Numerov), three points give fourth order.
CylinderSolver::Modes CylinderSolver::averaged(const Modes& g) const {
  const Eigen::Index inner = g.cols() - 2;
  Modes result = Modes::Zero(g.rows(), g.cols());
  result.middleCols(1, inner) =
      spacing_ * spacing_ / 12.0 * (g.leftCols(inner) + 10.0 * g.middleCols(1, inner) + g.rightCols(inner));
  return result;
}

CylinderSolver::Diffusion CylinderSolver::diffusion(double weight) const {
  Diffusion d{{wavenumbers_.size(), config_.rings}, Modes::Zero(wavenumbers_.size(), config_.rings), {}};
  const double part = spacing_ * spacing_ / 12.0;
  const auto factor = [&](int j) -> Eigen::ArrayXd {
    return wavenumbers_.square() + weight * config_.reynolds * radii_[j] * radii_[j];
  };
  for (int j = 1; j < config_.rings - 1; ++j) {
    d.matrix.lower.col(j) = 1.0 - part * factor(j - 1);
    d.matrix.diagonal.col(j) = -2.0 - 10.0 * part * factor(j);
    d.matrix.upper.col(j) = 1.0 - part * factor(j + 1);
  }
  // Vorticity is given at the wall and zero at the outer ring.
  d.matrix.diagonal.col(0) = d.matrix.diagonal.col(config_.rings - 1) = 1.0;
  d.matrix.factorise();

  d.response.col(0) = 1.0;
  d.matrix.solve(d.response);
  d.wall = wall_condition(d.response, poisson(d.response, 0.0));
  return d;
}

CylinderSolver::Modes CylinderSolver::poisson(const Modes& vorticity, double stream) const {
  const int last = config_.rings - 1;
  const Modes load = -(vorticity.rowwise() * radii_.square().transpose().cast<std::complex<double>>());
  Modes psi = averaged(load);
  // The vorticity ends at the last ring.
  psi.col(last) = spacing_ * spacing_ / 12.0 * (load.col(last - 1) + 10.0 * load.col(last));
  // The free stream is r sin(angle), whose first mode grows instead of falling.
  psi(1, last) += imaginary * stream * (1.0 - spacing_ * spacing_ / 12.0) * radii_[last] * std::sinh(spacing_);
  const Eigen::RowVectorXcd mean = psi.row(0);
  laplace_.solve(psi);
  // The mean follows from the wall alone, where it and its derivative are zero.
  // The first step is a Taylor series with differences of the load.
  const double h2 = spacing_ * spacing_;
  psi(0, 0) = 0.0;
  psi(0, 1) = h2 / 360.0 * (97.0 * load(0, 0) + 114.0 * load(0, 1) - 39.0 * load(0, 2) + 8.0 * load(0, 3));
  for (int j = 1; j < last; ++j) psi(0, j + 1) = 2.0 * psi(0, j) - psi(0, j - 1) + mean[j];
  return psi;
}

// Zero if the fluid sticks to the wall and the pressure returns to its value
// after one turn around it. The first is a condition on the derivative of the
// streamfunction, the second on that of the mean vorticity.
Eigen::ArrayXcd CylinderSolver::wall_condition(const Modes& vorticity, const Modes& streamfunction) const {
  Eigen::ArrayXcd result = wall_derivative(streamfunction);
  result[0] = wall_derivative(vorticity)[0];
  return result;
}

Eigen::ArrayXcd CylinderSolver::wall_derivative(const Modes& f) const {
  return (-25.0 * f.col(0) + 48.0 * f.col(1) - 36.0 * f.col(2) + 16.0 * f.col(3) - 3.0 * f.col(4)) /
         (12.0 * spacing_);
}

CylinderSolver::Modes CylinderSolver::radial_derivative(const Modes& f) const {
  const Eigen::Index last = f.cols() - 1, inner = f.cols() - 4;
  Modes result = Modes::Zero(f.rows(), f.cols());
  result.middleCols(2, inner) =
      8.0 * (f.middleCols(3, inner) - f.middleCols(1, inner)) - (f.rightCols(inner) - f.leftCols(inner));
  // Next to the edges the five points are not centred. On the edges the
  // derivative is not needed, because nothing is carried along there.
  result.col(1) = -3.0 * f.col(0) - 10.0 * f.col(1) + 18.0 * f.col(2) - 6.0 * f.col(3) + f.col(4);
  result.col(last - 1) = 3.0 * f.col(last) + 10.0 * f.col(last - 1) - 18.0 * f.col(last - 2) +
                         6.0 * f.col(last - 3) - f.col(last - 4);
  return result / (12.0 * spacing_);
}

CylinderSolver::Field CylinderSolver::to_grid(const Modes& modes) const {
  Field field(config_.angles, modes.cols());
  Eigen::VectorXcd spectrum;
  Eigen::VectorXd values(config_.angles);
  for (Eigen::Index j = 0; j < modes.cols(); ++j) {
    spectrum = modes.col(j).matrix() * static_cast<double>(config_.angles);
    fft_.inv(values, spectrum, config_.angles);
    field.col(j) = values.array();
  }
  return field;
}

CylinderSolver::Modes CylinderSolver::to_modes(const Field& field) const {
  Modes modes = Modes::Zero(wavenumbers_.size(), field.cols());
  Eigen::VectorXcd spectrum;
  Eigen::VectorXd values;
  for (Eigen::Index j = 0; j < field.cols(); ++j) {
    values = field.col(j).matrix();
    fft_.fwd(spectrum, values);
    modes.col(j).head(cutoff_ + 1) = spectrum.head(cutoff_ + 1).array() / config_.angles;
  }
  return modes;
}

void CylinderSolver::set_vorticity(const Field& vorticity) {
  if (vorticity.rows() != config_.angles || vorticity.cols() != config_.rings)
    throw std::invalid_argument("the vorticity does not fit the grid");
  vorticity_ = to_modes(vorticity);
  streamfunction_ = poisson(vorticity_, 1.0);
  time_ = 0.0;
  started_ = false;
}

CylinderSolver::Modes CylinderSolver::explicit_terms() const {
  const auto angle_derivative = [&](const Modes& f) -> Modes {
    return f.colwise() * (imaginary * wavenumbers_.cast<std::complex<double>>());
  };
  const Field convection =
      to_grid(angle_derivative(streamfunction_)) * to_grid(radial_derivative(vorticity_)) -
      to_grid(radial_derivative(streamfunction_)) * to_grid(angle_derivative(vorticity_));
  Modes terms = to_modes(convection);
  for (int j = 0; j < config_.rings; ++j)
    terms.col(j) = -terms.col(j) / (radii_[j] * radii_[j]) - damping_[j] * vorticity_.col(j);
  return terms;
}

void CylinderSolver::step() {
  const Modes terms = explicit_terms();
  Modes next = started_ ? Modes((2.0 * vorticity_ - 0.5 * previous_vorticity_) / config_.dt + 2.0 * terms -
                                previous_terms_)
                        : Modes(vorticity_ / config_.dt + terms);
  if (source_) next += to_modes(source_(time_ + config_.dt));
  next = averaged(-config_.reynolds * (next.rowwise() * radii_.square().transpose().cast<std::complex<double>>()));

  const Diffusion& diffusion = started_ ? later_ : first_;
  diffusion.matrix.solve(next);
  // The wall vorticity is the one for which the conditions at the wall hold.
  Eigen::ArrayXcd wall = Eigen::ArrayXcd::Zero(next.rows());
  wall.head(cutoff_ + 1) = -(wall_condition(next, poisson(next, 1.0)) / diffusion.wall).head(cutoff_ + 1);
  next += diffusion.response.colwise() * wall;

  previous_vorticity_ = std::exchange(vorticity_, next);
  previous_terms_ = terms;
  streamfunction_ = poisson(vorticity_, 1.0);
  time_ += config_.dt;
  started_ = true;
}

void CylinderSolver::advance(int steps) {
  for (int i = 0; i < steps; ++i) step();
  if (!vorticity_.allFinite()) throw std::runtime_error("the cylinder flow is not finite");
}

CylinderForces CylinderSolver::forces() const {
  const std::complex<double> wall = vorticity_(1, 0), slope = wall_derivative(vorticity_)[1];
  // Friction acts through the wall vorticity, pressure through its derivative
  // in log(r). Both only need the first mode, whose integrals with cos and sin
  // are 2 pi times its real part and minus 2 pi times its imaginary part.
  const std::complex<double> total = 2.0 * pi * wall_radius / config_.reynolds * (slope - wall);
  // A force of 1/2 has the coefficient one.
  return {-2.0 * total.imag(), -2.0 * total.real()};
}

double CylinderSolver::wake_length() const {
  const auto outward = [&](int j) {
    // The slope of the streamfunction in the angle, at angle zero.
    return -2.0 * (wavenumbers_ * streamfunction_.col(j).imag()).segment(1, cutoff_).sum() / radii_[j];
  };
  double before = outward(1);
  for (int j = 2; j < config_.rings && before < 0.0; ++j) {
    const double here = outward(j);
    if (here >= 0.0)
      return radii_[j - 1] + (radii_[j] - radii_[j - 1]) * before / (before - here) - wall_radius;
    before = here;
  }
  return 0.0;
}

}  // namespace rom
