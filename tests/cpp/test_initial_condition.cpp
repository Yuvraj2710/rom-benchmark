#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "rom/initial_condition.hpp"

TEST_CASE("the same identifier always gives the same field") {
  REQUIRE(rom::random_initial_condition({1, 0, 5}, 64) == rom::random_initial_condition({1, 0, 5}, 64));
}

TEST_CASE("seed, split and index each change the field") {
  const auto base = rom::random_coefficients({1, 2, 3});
  REQUIRE((base - rom::random_coefficients({9, 2, 3})).norm() > 1e-3);
  REQUIRE((base - rom::random_coefficients({1, 9, 3})).norm() > 1e-3);
  REQUIRE((base - rom::random_coefficients({1, 2, 9})).norm() > 1e-3);
  // Swapped numbers must not collide.
  REQUIRE((base - rom::random_coefficients({2, 1, 3})).norm() > 1e-3);
}

TEST_CASE("fields have zero mean and unit maximum") {
  for (std::uint32_t i = 0; i < 20; ++i) {
    const Eigen::VectorXd u = rom::random_initial_condition({7, 0, i}, 8192);
    REQUIRE(std::abs(u.mean()) < 1e-14);
    REQUIRE(std::abs(u.lpNorm<Eigen::Infinity>() - 1.0) < 1e-14);
  }
}

TEST_CASE("a field does not depend on the grid it is sampled on") {
  const Eigen::VectorXd fine = rom::random_initial_condition({3, 0, 0}, 1024);
  const Eigen::VectorXd coarse = rom::random_initial_condition({3, 0, 0}, 256);
  for (int j = 0; j < 256; ++j) REQUIRE(std::abs(coarse[j] - fine[4 * j]) < 1e-14);
}

TEST_CASE("coefficients follow the prescribed spectral decay") {
  constexpr int samples = 20000;
  Eigen::Matrix<double, rom::kInitialModes, 2> mean, square;
  mean.setZero();
  square.setZero();
  double cross = 0.0;
  for (std::uint32_t i = 0; i < samples; ++i) {
    const auto c = rom::random_coefficients({11, 0, i});
    mean += c / samples;
    square += c.cwiseAbs2() / samples;
    cross += c(0, 0) * c(0, 1) / samples;
  }
  // Five standard errors: sigma / sqrt(n) for a mean, sqrt(2 / n) relative for
  // a variance.
  const double error = 5.0 / std::sqrt(samples);
  for (int k = 1; k <= rom::kInitialModes; ++k) {
    const double sigma = rom::mode_deviation(k);
    for (int part = 0; part < 2; ++part) {
      REQUIRE(std::abs(mean(k - 1, part)) < error * sigma);
      REQUIRE(std::abs(square(k - 1, part) / (sigma * sigma) - 1.0) < std::sqrt(2.0) * error);
    }
  }
  REQUIRE(std::abs(cross) < error * std::pow(rom::mode_deviation(1), 2));
}

TEST_CASE("fields agree between platforms") {
  // Recorded on macOS arm64. Math libraries may differ in the last bits, so
  // this allows a few units of round-off but not a different random stream.
  const auto c = rom::random_coefficients({1, 2, 3});
  REQUIRE(std::abs(c(0, 0) - 0.031331912201421321) < 1e-15);
  REQUIRE(std::abs(c(0, 1) - 0.43142651544507182) < 1e-15);
  REQUIRE(std::abs(c(9, 1) - -0.00053339381957996006) < 1e-15);
}
