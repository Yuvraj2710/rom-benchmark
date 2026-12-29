// Solves the flow past a cylinder from an initial vorticity field. The history
// has one row per saved time: time, drag, lift and wake length. The fields are
// the initial one and that of every so many saved times, one per row. A field
// goes ring by ring from the wall outwards.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/cylinder.hpp"
#include "rom/npy.hpp"

int main(int argc, char** argv) {
  if (argc != 11) {
    std::cerr << "usage: cylinder_solve <initial.npy> <history.npy> <fields.npy> <outer_radius> <sponge_start>"
                 " <reynolds> <dt> <steps_per_save> <saves> <saves_per_field>\n";
    return 2;
  }
  try {
    const rom::RowMatrix initial = rom::read_npy(argv[1]);
    const int angles = static_cast<int>(initial.cols()), rings = static_cast<int>(initial.rows());
    const int steps = std::stoi(argv[8]), saves = std::stoi(argv[9]), per_field = std::stoi(argv[10]);
    if (steps < 1 || saves < 1 || per_field < 1) throw std::runtime_error("counts must be positive");
    rom::CylinderSolver solver(
        {angles, rings, std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6]), std::stod(argv[7])});
    solver.set_vorticity(initial.transpose().array());
    rom::RowMatrix history(saves, 4), fields(saves / per_field + 1, initial.size());
    const auto keep = [&](int row) {
      const rom::CylinderSolver::Field field = solver.vorticity();
      fields.row(row) = field.reshaped().matrix().transpose();
    };
    keep(0);
    for (int i = 1; i <= saves; ++i) {
      solver.advance(steps);
      const rom::CylinderForces forces = solver.forces();
      history.row(i - 1) << solver.time(), forces.drag, forces.lift, solver.wake_length();
      if (i % per_field == 0) keep(i / per_field);
    }
    rom::write_npy(argv[2], history);
    rom::write_npy(argv[3], fields);
  } catch (const std::exception& error) {
    std::cerr << "cylinder_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
