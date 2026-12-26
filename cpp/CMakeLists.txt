cmake_minimum_required(VERSION 3.24)
project(rom_benchmark LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(cmake/dependencies.cmake)

add_library(rom src/npy.cpp)
target_include_directories(rom PUBLIC include)
target_compile_features(rom PUBLIC cxx_std_17)
set_target_properties(rom PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(rom PUBLIC Eigen3::Eigen)
# Compilers differ in when they fuse multiply and add, which changes the last
# bit of results. Turning it off keeps regenerated data reproducible.
target_compile_options(rom PUBLIC -ffp-contract=off PRIVATE -Wall -Wextra -Wpedantic)

add_executable(npy_fixture apps/npy_fixture.cpp)
target_link_libraries(npy_fixture PRIVATE rom)

include(CTest)
if(BUILD_TESTING)
  add_executable(unit_tests ../tests/cpp/test_npy.cpp)
  target_link_libraries(unit_tests PRIVATE rom Catch2::Catch2WithMain)
  include(Catch)
  catch_discover_tests(unit_tests)
endif()
