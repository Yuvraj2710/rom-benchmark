#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#include "rom/cylinder.hpp"

namespace {

using Field = rom::CylinderSolver::Field;

constexpr double pi = 3.14159265358979323846;

// A sum of c r^k, times exp(1/4 - r^2). Derivatives have the same form.
struct Radial {
  std::map<int, double> terms;

  double operator()(double r) const {
    double sum = 0.0;
    for (const auto& [k, c] : terms) sum += c * std::pow(r, k);
    return sum * std::exp(0.25 - r * r);
  }
  Radial derivative() const {
    Radial d;
    for (const auto& [k, c] : terms) {
      d.terms[k - 1] += c * k;
      d.terms[k + 1] -= 2.0 * c;
    }
    return d;
  }
  // Of this function times the cosine or sine of m times the angle.
  Radial laplacian(int m) const {
    Radial result = derivative().derivative();
    for (const auto& [k, c] : derivative().terms) result.terms[k - 1] += c;
    for (const auto& [k, c] : terms) result.terms[k - 2] -= m * m * c;
    return result;
  }
  Radial negative() const {
    Radial result = *this;
    for (auto& term : result.terms) term.second = -term.second;
    return result;
  }
};

// One part of a constructed flow: radial(r) cos(m angle - phase) amplitude(t).
struct Part {
  int m;
  double phase;
  Radial radial;
  double constant, sine, cosine;  // of the amplitude
  // Built once, because the source needs them at every point.
  Radial slope = radial.derivative();
  Radial vorticity = radial.laplacian(m).negative();
  Radial vorticity_slope = vorticity.derivative();
  Radial vorticity_laplacian = vorticity.laplacian(m);

  double amplitude(double t) const { return constant + sine * std::sin(t) + cosine * std::cos(t); }
  double rate(double t) const { return sine * std::cos(t) - cosine * std::sin(t); }
};

// A flow with no slip at the wall and a free stream far away. It does not solve
// the equations, but the source that makes it a solution is known.
class ConstructedFlow {
 public:
  explicit ConstructedFlow(double reynolds) : reynolds_(reynolds) {
    const Radial square{{{4, 1.0}, {2, -0.5}, {0, 0.0625}}};  // (r^2 - 1/4)^2
    Radial fourth;
    for (const auto& [a, x] : square.terms)
      for (const auto& [b, y] : square.terms) fourth.terms[a + b] += x * y;
    parts_ = {{1, pi / 2, {{{1, -1.0}, {-1, 0.25}}}, 1.0, 0.0, 0.0},
              {2, pi / 2, square, 0.0, 0.0, 1.0},
              {1, 0.0, square, 0.0, 0.5, 0.0},
              {0, 0.0, fourth, 0.0, 0.3, 0.0}};
  }

  double vorticity(double r, double angle, double t) const {
    double sum = 0.0;
    for (const Part& p : parts_)
      sum += p.vorticity(r) * std::cos(p.m * angle - p.phase) * p.amplitude(t);
    return sum;
  }

  double streamfunction(double r, double angle, double t) const {
    double sum = (r - 0.25 / r) * std::sin(angle);
    for (const Part& p : parts_) sum += p.radial(r) * std::cos(p.m * angle - p.phase) * p.amplitude(t);
    return sum;
  }

  double source(double r, double angle, double t) const {
    double psi_r = (1.0 + 0.25 / (r * r)) * std::sin(angle), psi_a = (r - 0.25 / r) * std::cos(angle);
    double rate = 0.0, w_r = 0.0, w_a = 0.0, diffusion = 0.0;
    for (const Part& p : parts_) {
      const double w = p.vorticity(r);
      const double c = std::cos(p.m * angle - p.phase), s = -p.m * std::sin(p.m * angle - p.phase);
      const double a = p.amplitude(t);
      psi_r += p.slope(r) * c * a;
      psi_a += p.radial(r) * s * a;
      rate += w * c * p.rate(t);
      w_r += p.vorticity_slope(r) * c * a;
      w_a += w * s * a;
      diffusion += p.vorticity_laplacian(r) * c * a;
    }
    return rate + (psi_a * w_r - psi_r * w_a) / r - diffusion / reynolds_;
  }

 private:
  double reynolds_;
  std::vector<Part> parts_;
};

template <class Function>
Field on_grid(const rom::CylinderSolver& solver, int angles, Function f) {
  Field field(angles, solver.radii().size());
  for (Eigen::Index j = 0; j < field.cols(); ++j)
    for (int i = 0; i < angles; ++i) field(i, j) = f(solver.radii()[j], 2.0 * pi * i / angles);
  return field;
}

struct Errors {
  double vorticity, streamfunction;
};

Errors constructed_errors(int rings, double dt) {
  const double reynolds = 20.0, end = 1.0;
  const int angles = 24;
  const ConstructedFlow flow(reynolds);
  rom::CylinderSolver solver({angles, rings, 6.0, 6.0, reynolds, dt});
  const auto at = [&](double t) {
    return on_grid(solver, angles, [&](double r, double a) { return flow.vorticity(r, a, t); });
  };
  solver.set_vorticity(at(0.0));
  solver.set_source([&](double t) {
    return on_grid(solver, angles, [&](double r, double a) { return flow.source(r, a, t); });
  });
  solver.advance(static_cast<int>(std::lround(end / dt)));
  const Field psi =
      on_grid(solver, angles, [&](double r, double a) { return flow.streamfunction(r, a, end); });
  return {(solver.vorticity() - at(end)).abs().maxCoeff(), (solver.streamfunction() - psi).abs().maxCoeff()};
}

Field no_vorticity(int angles, int rings) { return Field::Zero(angles, rings); }

}  // namespace

TEST_CASE("the cylinder solver converges to a constructed flow at fourth order in the radius") {
  // The time step has second order, so it falls with the square of the spacing.
  const Errors coarse = constructed_errors(61, 0.01), fine = constructed_errors(121, 0.0025);
  INFO("vorticity " << coarse.vorticity << " " << fine.vorticity << ", streamfunction "
                    << coarse.streamfunction << " " << fine.streamfunction);
  CHECK(std::log2(coarse.vorticity / fine.vorticity) > 3.7);
  CHECK(std::log2(coarse.streamfunction / fine.streamfunction) > 3.7);
  // The largest vorticity of this flow is about 7.
  CHECK(fine.vorticity < 0.002);
}

TEST_CASE("the time step alone has second order") {
  const ConstructedFlow flow(20.0);
  const auto run = [&](double dt) {
    rom::CylinderSolver solver({24, 61, 6.0, 6.0, 20.0, dt});
    solver.set_vorticity(on_grid(solver, 24, [&](double r, double a) { return flow.vorticity(r, a, 0.0); }));
    solver.set_source([&](double t) {
      return on_grid(solver, 24, [&](double r, double a) { return flow.source(r, a, t); });
    });
    solver.advance(static_cast<int>(std::lround(1.0 / dt)));
    return solver.vorticity();
  };
  // Differences between steps on one grid do not contain the spatial error.
  const Field a = run(0.01), b = run(0.005), c = run(0.0025);
  CHECK(std::log2((a - b).abs().maxCoeff() / (b - c).abs().maxCoeff()) > 1.9);
}

TEST_CASE("the fluid sticks to the wall") {
  rom::CylinderSolver solver({64, 80, 20.0, 15.0, 100.0, 0.01});
  solver.advance(50);
  const Field psi = solver.streamfunction();
  const double h = std::log(solver.radii()[1] / solver.radii()[0]);
  CHECK(psi.col(0).abs().maxCoeff() < 1e-14);
  const Eigen::ArrayXd slip =
      (-25.0 * psi.col(0) + 48.0 * psi.col(1) - 36.0 * psi.col(2) + 16.0 * psi.col(3) - 3.0 * psi.col(4)) /
      (12.0 * h);
  // The mean has no condition of its own, so only the error of the difference is left.
  CHECK((slip - slip.mean()).abs().maxCoeff() < 1e-12);
  CHECK(std::abs(slip.mean()) < h * h * h * h * solver.vorticity().col(0).abs().maxCoeff());
}

// In an unbounded fluid the force on a body at rest follows from the rate of
// change of the first moments of the vorticity. If the total vorticity is not
// zero, the free stream carries it along, which must be subtracted. This uses
// the whole field and not the wall.
TEST_CASE("forces agree with the momentum of the vorticity") {
  const int angles = 96;
  const auto mismatch = [&](int rings, double dt) {
    rom::CylinderSolver solver({angles, rings, 20.0, 20.0, 100.0, dt});
    // Two vortices break the symmetry, so that there is lift.
    solver.set_vorticity(on_grid(solver, angles, [](double r, double a) {
      const double x = r * std::cos(a) - 1.0, y = r * std::sin(a);
      const auto vortex = [&](double height) {
        return 6.0 * std::exp(-(x * x + (y - height) * (y - height)) / 0.08);
      };
      return vortex(0.4) - vortex(-1.2);
    }));
    // The total, and the moments in y and x.
    const auto moments = [&] {
      const Field w = solver.vorticity();
      const double h = std::log(solver.radii()[1] / solver.radii()[0]);
      Eigen::Array3d sum = Eigen::Array3d::Zero();
      for (int j = 0; j < rings; ++j)
        for (int i = 0; i < angles; ++i) {
          const double r = solver.radii()[j], a = 2.0 * pi * i / angles;
          const double part = w(i, j) * r * r * h * 2.0 * pi / angles * (j == 0 ? 0.5 : 1.0);
          sum += part * Eigen::Array3d(1.0, r * std::sin(a), r * std::cos(a));
        }
      return sum;
    };
    const int half = static_cast<int>(std::lround(0.05 / dt));
    solver.advance(static_cast<int>(std::lround(1.0 / dt)) - half);
    const Eigen::Array3d before = moments();
    solver.advance(half);
    const rom::CylinderForces forces = solver.forces();
    solver.advance(half);
    const Eigen::Array3d after = moments(), rate = (after - before) / 0.1;
    // A test of the lift means little if there is none.
    CHECK(std::abs(forces.lift) > 0.1);
    return std::max(std::abs(forces.drag + 2.0 * rate[1]), std::abs(forces.lift - 2.0 * (rate[2] - after[0])));
  };
  const double coarse = mismatch(100, 0.01), fine = mismatch(400, 0.0025);
  INFO("mismatch " << coarse << " and " << fine);
  CHECK(fine < 0.005);
  CHECK(fine < 0.2 * coarse);
}

TEST_CASE("a symmetric flow stays symmetric and has no lift") {
  rom::CylinderSolver solver({64, 60, 20.0, 15.0, 40.0, 0.01});
  solver.advance(200);
  CHECK(std::abs(solver.forces().lift) < 1e-12);
  CHECK(solver.forces().drag > 1.0);
  CHECK(solver.wake_length() > 0.1);
  const Field w = solver.vorticity();
  for (int i = 1; i < 32; ++i) CHECK((w.row(i) + w.row(64 - i)).abs().maxCoeff() < 1e-11);
}

TEST_CASE("modes that the rings do not resolve are left out") {
  // With all 63 modes that the angles allow, both runs blow up within one time unit.
  for (const int rings : {57, 70}) {
    rom::CylinderSolver solver({192, rings, 30.0, 20.0, 100.0, 0.005});
    solver.advance(400);
    CHECK(solver.forces().drag < 2.0);
    CHECK(solver.cutoff() < 63);
  }
  CHECK(rom::CylinderSolver({192, 113, 30.0, 20.0, 100.0, 0.005}).cutoff() == 63);
}

TEST_CASE("a run repeats and can be set back to its start") {
  rom::CylinderSolver solver({32, 40, 10.0, 8.0, 100.0, 0.01});
  solver.advance(20);
  const Field first = solver.vorticity();
  solver.set_vorticity(no_vorticity(32, 40));
  CHECK(solver.time() == 0.0);
  solver.advance(20);
  CHECK((solver.vorticity() == first).all());
}

TEST_CASE("the cylinder solver refuses bad input") {
  CHECK_THROWS_AS(rom::CylinderSolver({33, 40, 10.0, 8.0, 100.0, 0.01}), std::invalid_argument);
  CHECK_THROWS_AS(rom::CylinderSolver({32, 4, 10.0, 8.0, 100.0, 0.01}), std::invalid_argument);
  CHECK_THROWS_AS(rom::CylinderSolver({32, 40, 0.5, 8.0, 100.0, 0.01}), std::invalid_argument);
  CHECK_THROWS_AS(rom::CylinderSolver({32, 40, 10.0, 8.0, 0.0, 0.01}), std::invalid_argument);
  rom::CylinderSolver solver({32, 40, 10.0, 8.0, 100.0, 0.01});
  CHECK_THROWS_AS(solver.set_vorticity(no_vorticity(32, 41)), std::invalid_argument);
  rom::CylinderSolver large_step({64, 60, 20.0, 15.0, 100.0, 0.5});
  CHECK_THROWS_AS(large_step.advance(200), std::runtime_error);
}
