#pragma once

#include <chrono>
#include <functional>
#include <iostream>

// Prints the seconds of every repetition as JSON. The checksum is printed so
// that the compiler cannot drop the work.
inline void report(int repeats, const std::function<double()>& run) {
  double checksum = run();  // not timed: fills caches and transform plans
  std::cout << "{\"seconds\": [";
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    checksum += run();
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << (i ? ", " : "") << elapsed.count();
  }
  std::cout << "], \"checksum\": " << checksum << "}\n";
}
