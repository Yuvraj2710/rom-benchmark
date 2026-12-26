#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <stdexcept>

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
