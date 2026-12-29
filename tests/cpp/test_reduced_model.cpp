#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "rom/reduced_model.hpp"

TEST_CASE("convection sums every pair once") {
  rom::RowMatrix q(2, 3);
  q << 1.0, 10.0, 100.0, 2.0, 20.0, 200.0;
  rom::ReducedModel model(Eigen::Array2d(0.0, 0.0), q);
  Eigen::ArrayXd result(2);
  model.convection(Eigen::Array2d(3.0, 5.0), result);
  // Pairs are 9, 15 and 25.
  REQUIRE(result[0] == 9.0 + 150.0 + 2500.0);
  REQUIRE(result[1] == 18.0 + 300.0 + 5000.0);
}

TEST_CASE("a model with a known solution is reproduced") {
  // da/dt = -r a - a^2 gives a = r a0 / ((r + a0) exp(r t) - a0).
  const double rate = 0.7, a0 = 2.0, end = 1.0;
  rom::ReducedModel model(Eigen::ArrayXd::Zero(1), rom::RowMatrix::Constant(1, 1, -1.0));
  const double exact = rate * a0 / ((rate + a0) * std::exp(rate * end) - a0);
  const auto error = [&](int steps) {
    const auto states = rom::solve_reduced(model, Eigen::ArrayXd::Constant(1, a0),
                                           Eigen::ArrayXd::Constant(1, rate), end / steps, steps, 1);
    return std::abs(states(1, 0) - exact);
  };
  REQUIRE(error(200) < 1e-9);
  // At larger steps the error changes sign, and the ratio means nothing.
  const double order = std::log2(error(160) / error(320));
  REQUIRE(order > 3.8);
  REQUIRE(order < 4.2);
}

TEST_CASE("a blow-up is reported as NaN from that time on") {
  // da/dt = a^2 from a = 1 is infinite at t = 1.
  rom::ReducedModel model(Eigen::ArrayXd::Zero(1), rom::RowMatrix::Constant(1, 1, 1.0));
  const auto states = rom::solve_reduced(model, Eigen::ArrayXd::Ones(1), Eigen::ArrayXd::Zero(1), 0.01, 50, 8);
  REQUIRE(std::abs(states(1, 0) - 2.0) < 1e-6);
  REQUIRE(std::isnan(states(8, 0)));
}

TEST_CASE("operators of inconsistent size are refused") {
  REQUIRE_THROWS_AS(rom::ReducedModel(Eigen::ArrayXd::Zero(3), rom::RowMatrix::Zero(3, 5)),
                    std::invalid_argument);
}

namespace {

// Two copies of a model without convection. The rates make the steepness of a
// state easy to choose, and the second basis swaps the two modes.
rom::LocalModels swapped(double limit, double margin) {
  rom::LocalModels local{{}, {}, {limit}, margin};
  rom::RowMatrix swap(2, 2);
  swap << 0.0, 1.0, 1.0, 0.0;
  const rom::RowMatrix same = rom::RowMatrix::Identity(2, 2);
  local.models.emplace_back(Eigen::Array2d(1.0, 9.0), rom::RowMatrix::Zero(2, 3));
  local.models.emplace_back(Eigen::Array2d(9.0, 1.0), rom::RowMatrix::Zero(2, 3));
  local.transfer = {{same, swap}, {swap, same}};
  return local;
}

}  // namespace

TEST_CASE("the steepness of a single mode is its rate") {
  REQUIRE(rom::steepness(Eigen::Array2d(1.0, 9.0), Eigen::Array2d(0.0, 0.3)) == 9.0);
  REQUIRE(rom::steepness(Eigen::Array2d(1.0, 9.0), Eigen::Array2d(1.0, 1.0)) == 82.0 / 10.0);
  REQUIRE(rom::steepness(Eigen::Array2d(0.0, 9.0), Eigen::Array2d(1.0, 0.0)) == 0.0);
}

TEST_CASE("one group gives exactly the plain model") {
  rom::RowMatrix q(2, 3);
  q << 0.1, -0.2, 0.3, -0.3, 0.2, -0.1;
  const Eigen::Array2d rates(1.0, 4.0), start(0.7, -0.4);
  rom::ReducedModel model(rates, q);
  rom::LocalModels local{{model}, {{rom::RowMatrix::Identity(2, 2)}}, {}, 0.1};
  const auto plain = rom::solve_reduced(model, start, 0.3 * rates, 0.01, 5, 20);
  const auto run = rom::solve_local(local, {start}, 0.0, 0.3, 0.01, 5, 20);
  REQUIRE((run.states.array() == plain.array()).all());
}

TEST_CASE("a run moves to the smooth basis once it is clearly below the limit") {
  // The rough mode decays faster, so the steepness falls from 8.2 to 1.
  const Eigen::Array2d smooth(1.0, 1.0);
  auto wide = swapped(5.0, 0.5), narrow = swapped(5.0, 0.0);
  const double nu = 0.1, dt = 0.05;
  const auto late = rom::solve_local(wide, {smooth, smooth}, 8.2, nu, dt, 1, 100);
  const auto early = rom::solve_local(narrow, {smooth, smooth}, 8.2, nu, dt, 1, 100);
  const auto first = [](const rom::LocalRun& run) {
    return std::find(run.group.begin(), run.group.end(), 0) - run.group.begin();
  };
  REQUIRE(late.group[0] == 1);
  REQUIRE(late.group[100] == 0);
  REQUIRE(first(early) < first(late));
  // The solution must not notice the change of basis.
  for (int i = 0; i <= 100; ++i) {
    const double t = i * dt;
    const int rough = late.group[i] == 0 ? 1 : 0;
    REQUIRE(std::abs(late.states(i, rough) - std::exp(-9.0 * nu * t)) < 1e-12);
    REQUIRE(std::abs(late.states(i, 1 - rough) - std::exp(-nu * t)) < 1e-12);
  }
}

TEST_CASE("a run moves to the steep basis as soon as the limit is passed") {
  // Convection moves energy from the smooth to the rough mode and conserves it.
  auto local = swapped(3.0, 0.1);
  rom::RowMatrix q(2, 3), swapped_q(2, 3);
  q << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0;
  swapped_q << 0.0, 0.0, 1.0, 0.0, -1.0, 0.0;
  local.models[0] = rom::ReducedModel(Eigen::Array2d(1.0, 9.0), q);
  local.models[1] = rom::ReducedModel(Eigen::Array2d(9.0, 1.0), swapped_q);
  const auto run = rom::solve_local(local, {Eigen::Array2d(1.0, 0.0), Eigen::Array2d(0.0, 1.0)}, 1.0, 0.0, 0.01, 1, 200);
  REQUIRE(run.group.front() == 0);
  REQUIRE(run.group.back() == 1);
  for (int i = 0; i < 200; ++i) {
    const auto& rates = local.models[run.group[i]].rates();
    const Eigen::ArrayXd a = run.states.row(i).transpose().array();
    if (rom::steepness(rates, a) > 3.0) REQUIRE(run.group[i + 1] == 1);
    REQUIRE(std::abs(run.states.row(i).squaredNorm() - 1.0) < 1e-9);
  }
}

TEST_CASE("a blow-up of the local model is reported as NaN") {
  rom::ReducedModel model(Eigen::ArrayXd::Zero(1), rom::RowMatrix::Constant(1, 1, 1.0));
  rom::LocalModels local{{model}, {{rom::RowMatrix::Identity(1, 1)}}, {}, 0.1};
  const auto run = rom::solve_local(local, {Eigen::ArrayXd::Ones(1)}, 0.0, 0.0, 0.01, 50, 8);
  REQUIRE(std::abs(run.states(1, 0) - 2.0) < 1e-6);
  REQUIRE(std::isnan(run.states(8, 0)));
}

TEST_CASE("local models that do not fit together are refused") {
  auto local = swapped(5.0, 0.1);
  const Eigen::ArrayXd a = Eigen::Array2d(1.0, 1.0);
  REQUIRE_THROWS_AS(rom::solve_local(local, {a}, 0.0, 0.1, 0.1, 1, 1), std::invalid_argument);
  local.transfer[0][1] = rom::RowMatrix::Zero(3, 2);
  REQUIRE_THROWS_AS(rom::solve_local(local, {a, a}, 0.0, 0.1, 0.1, 1, 1), std::invalid_argument);
}
