// Solves the flow past a cylinder from an initial vorticity field. The history
// has one row per saved time: time, drag, lift and wake length. The last
// vorticity field can be saved as well. Fields have one row per ring.
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rom/cylinder.hpp"
#include "rom/npy.hpp"

int main(int argc, char** argv) {
  if (argc != 9 && argc != 10) {
    std::cerr << "usage: cylinder_solve <initial.npy> <history.npy> <outer_radius> <sponge_start> <reynolds>"
                 " <dt> <steps_per_save> <saves> [<last.npy>]\n";
    return 2;
  }
  try {
    const rom::RowMatrix initial = rom::read_npy(argv[1]);
    const int steps = std::stoi(argv[7]), saves = std::stoi(argv[8]);
    if (steps < 1 || saves < 1) throw std::runtime_error("step counts must be positive");
    const int angles = static_cast<int>(initial.cols()), rings = static_cast<int>(initial.rows());
    rom::CylinderSolver solver(
        {angles, rings, std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6])});
    solver.set_vorticity(initial.transpose().array());
    rom::RowMatrix history(saves, 4);
    for (int i = 0; i < saves; ++i) {
      solver.advance(steps);
      const rom::CylinderForces forces = solver.forces();
      history.row(i) << solver.time(), forces.drag, forces.lift, solver.wake_length();
    }
    rom::write_npy(argv[2], history);
    if (argc == 10) rom::write_npy(argv[9], solver.vorticity().matrix().transpose());
  } catch (const std::exception& error) {
    std::cerr << "cylinder_solve: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
