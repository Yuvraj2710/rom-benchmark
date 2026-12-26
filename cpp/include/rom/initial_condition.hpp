#pragma once

#include <Eigen/Core>
#include <cstdint>

namespace rom {

// Names one random field. Each field has its own random stream, so changing
// the size or order of a dataset does not change the fields in it.
struct FieldId {
  std::uint32_t seed;
  std::uint32_t split;
  std::uint32_t index;
};

constexpr int kInitialModes = 10;

// Standard deviation of the sine and cosine coefficients of mode k.
double mode_deviation(int k);

// Row k - 1 holds the independent normal coefficients of cos(kx) and sin(kx).
Eigen::Matrix<double, kInitialModes, 2> random_coefficients(const FieldId& id);

// The field with these coefficients, scaled to a maximum absolute value of
// one, on the grid x_j = 2 pi j / points. Its mean is zero.
Eigen::VectorXd random_initial_condition(const FieldId& id, int points);

}  // namespace rom
