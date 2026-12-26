include(FetchContent)

# Exact archives with checksums, so a build never picks up a system copy of a
# different version.
FetchContent_Declare(
  Eigen3
  URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
  URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
  # Eigen is header-only here. Pointing at a folder without a CMakeLists.txt
  # skips its own build, which would add hundreds of tests to ctest.
  SOURCE_SUBDIR do-not-build)
FetchContent_MakeAvailable(Eigen3)

add_library(rom_eigen INTERFACE)
add_library(Eigen3::Eigen ALIAS rom_eigen)
target_include_directories(rom_eigen SYSTEM INTERFACE ${eigen3_SOURCE_DIR})

FetchContent_Declare(
  Catch2
  URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
  URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d)
FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${Catch2_SOURCE_DIR}/extras)
