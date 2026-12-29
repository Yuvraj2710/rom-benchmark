#pragma once

#include <stdexcept>
#include <string>

#include "rom/npy.hpp"
#include "rom/reduced_model.hpp"

// Reads limits.npy (absent for one group) and, for each group g, rates_g.npy,
// quadratic_g.npy and transfer_g_h.npy to each group h.
inline rom::LocalModels read_local_models(const std::string& folder, int groups, double margin) {
  if (groups < 1) throw std::runtime_error("need at least one group");
  const auto read = [&](const std::string& name) { return rom::read_npy(folder + "/" + name + ".npy"); };
  rom::LocalModels local{{}, {}, {}, margin};
  for (int g = 0; g < groups; ++g) {
    const std::string id = std::to_string(g);
    local.models.emplace_back(read("rates_" + id).row(0).transpose().array(), read("quadratic_" + id));
    local.transfer.emplace_back();
    for (int to = 0; to < groups; ++to)
      local.transfer.back().push_back(read("transfer_" + id + "_" + std::to_string(to)));
  }
  if (groups > 1) {
    const rom::RowMatrix limits = read("limits");
    local.limits.assign(limits.data(), limits.data() + limits.size());
  }
  return local;
}
