// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <vector>

namespace grt {

bool computeOverflowCuda(const std::vector<float>& capacities,
                         const std::vector<float>& usages,
                         std::vector<float>& congestions,
                         std::vector<float>& overflows,
                         std::string& error);

bool computeOverflowSummaryCuda(const std::vector<float>& capacities,
                                const std::vector<float>& usages,
                                double& total_overflow,
                                float& max_overflow,
                                std::string& error);

bool computeRouteOverflowCuda(const std::vector<int>& capacities,
                              const std::vector<double>& usages,
                              int& total_overflow,
                              int& max_overflow,
                              int& total_usage,
                              std::string& error);

}  // namespace grt
