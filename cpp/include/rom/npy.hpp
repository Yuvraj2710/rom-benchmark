#pragma once

#include <Eigen/Core>
#include <string>

namespace rom {

// Row-major, so that a row (one snapshot) is contiguous in memory and on disk.
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The version 1.0 .npy header for a C-ordered float64 array of this shape.
std::string npy_header(Eigen::Index rows, Eigen::Index cols);

// Writes a 2D float64 array. Throws std::runtime_error if the file cannot be
// written completely.
void write_npy(const std::string& path, const RowMatrix& array);

// Reads a file in the format of docs/data_format.md. Throws std::runtime_error
// for any other type, order or number of dimensions, and for truncated files.
RowMatrix read_npy(const std::string& path);

}  // namespace rom
