cmake_minimum_required(VERSION 3.24)
project(rom_benchmark LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(cmake/dependencies.cmake)

add_library(rom src/burgers.cpp src/corrected_solver.cpp src/cylinder.cpp src/initial_condition.cpp src/npy.cpp src/reduced_model.cpp)
target_include_directories(rom PUBLIC include)
target_compile_features(rom PUBLIC cxx_std_17)
set_target_properties(rom PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(rom PUBLIC Eigen3::Eigen)
# Compilers differ in when they fuse multiply and add, which changes the last
# bit of results. Turning it off keeps regenerated data reproducible.
target_compile_options(rom PUBLIC -ffp-contract=off PRIVATE -Wall -Wextra -Wpedantic)

add_executable(npy_fixture apps/npy_fixture.cpp)
target_link_libraries(npy_fixture PRIVATE rom)

add_executable(burgers_solve apps/burgers_solve.cpp)
target_link_libraries(burgers_solve PRIVATE rom)

add_executable(random_fields apps/random_fields.cpp)
target_link_libraries(random_fields PRIVATE rom)

add_executable(reduced_solve apps/reduced_solve.cpp)
target_link_libraries(reduced_solve PRIVATE rom)

add_executable(local_solve apps/local_solve.cpp)
target_link_libraries(local_solve PRIVATE rom)

add_executable(corrected_solve apps/corrected_solve.cpp)
target_link_libraries(corrected_solve PRIVATE rom)

add_executable(cylinder_solve apps/cylinder_solve.cpp)
target_link_libraries(cylinder_solve PRIVATE rom)

add_executable(time_corrected apps/time_corrected.cpp)
target_link_libraries(time_corrected PRIVATE rom)

add_executable(time_local apps/time_local.cpp)
target_link_libraries(time_local PRIVATE rom)

add_executable(time_solvers apps/time_solvers.cpp)
target_link_libraries(time_solvers PRIVATE rom)

find_package(Threads REQUIRED)
add_executable(generate_split apps/generate_split.cpp)
target_link_libraries(generate_split PRIVATE rom Threads::Threads)

# Results files quote this program, so that numbers can be traced to a build.
string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type}} -ffp-contract=off" ROM_FLAGS)
configure_file(cmake/build_info.cpp.in build_info.cpp @ONLY)
add_executable(build_info ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp)
target_link_libraries(build_info PRIVATE rom)

include(CTest)
if(BUILD_TESTING)
  add_executable(unit_tests
    ../tests/cpp/test_burgers.cpp
    ../tests/cpp/test_conservation.cpp
    ../tests/cpp/test_corrected_solver.cpp
    ../tests/cpp/test_cylinder.cpp
    ../tests/cpp/test_initial_condition.cpp
    ../tests/cpp/test_npy.cpp
    ../tests/cpp/test_reduced_model.cpp)
  target_link_libraries(unit_tests PRIVATE rom Catch2::Catch2WithMain)
  include(Catch)
  catch_discover_tests(unit_tests)
endif()
