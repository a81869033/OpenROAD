// SPDX-License-Identifier: BSD-3-Clause

#include "OverflowCuda.h"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace grt {
namespace {

__global__ void computeOverflowKernel(const float* capacities,
                                      const float* usages,
                                      float* congestions,
                                      float* overflows,
                                      int count)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }

  const float capacity = capacities[idx];
  const float usage = usages[idx];
  congestions[idx] = capacity > 0.0F ? (usage * 100.0F) / capacity : 0.0F;
  const float overflow = usage - capacity;
  overflows[idx] = overflow > 0.0F ? overflow : 0.0F;
}

__global__ void computeOverflowSummaryKernel(const float* capacities,
                                             const float* usages,
                                             double* block_sums,
                                             float* block_maxes,
                                             int count)
{
  __shared__ double shared_sums[256];
  __shared__ float shared_maxes[256];

  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  float overflow = 0.0F;
  if (idx < count) {
    overflow = usages[idx] - capacities[idx];
    if (overflow < 0.0F) {
      overflow = 0.0F;
    }
  }

  shared_sums[tid] = static_cast<double>(overflow);
  shared_maxes[tid] = overflow;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sums[tid] += shared_sums[tid + stride];
      shared_maxes[tid] = max(shared_maxes[tid], shared_maxes[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    block_sums[blockIdx.x] = shared_sums[0];
    block_maxes[blockIdx.x] = shared_maxes[0];
  }
}

__global__ void computeRouteOverflowKernel(const int* capacities,
                                           const double* usages,
                                           long long* block_overflow_sums,
                                           int* block_overflow_maxes,
                                           double* block_usage_sums,
                                           int count)
{
  __shared__ long long shared_overflow_sums[256];
  __shared__ int shared_overflow_maxes[256];
  __shared__ double shared_usage_sums[256];

  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  int overflow = 0;
  double usage = 0.0;
  if (idx < count) {
    usage = usages[idx];
    overflow = static_cast<int>(usage - capacities[idx]);
    if (overflow < 0) {
      overflow = 0;
    }
  }

  shared_overflow_sums[tid] = static_cast<long long>(overflow);
  shared_overflow_maxes[tid] = overflow;
  shared_usage_sums[tid] = usage;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_overflow_sums[tid] += shared_overflow_sums[tid + stride];
      shared_overflow_maxes[tid]
          = max(shared_overflow_maxes[tid], shared_overflow_maxes[tid + stride]);
      shared_usage_sums[tid] += shared_usage_sums[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    block_overflow_sums[blockIdx.x] = shared_overflow_sums[0];
    block_overflow_maxes[blockIdx.x] = shared_overflow_maxes[0];
    block_usage_sums[blockIdx.x] = shared_usage_sums[0];
  }
}

bool setCudaError(cudaError_t status, const char* context, std::string& error)
{
  if (status == cudaSuccess) {
    return false;
  }
  error = std::string(context) + ": " + cudaGetErrorString(status);
  return true;
}

}  // namespace

bool computeOverflowCuda(const std::vector<float>& capacities,
                         const std::vector<float>& usages,
                         std::vector<float>& congestions,
                         std::vector<float>& overflows,
                         std::string& error)
{
  error.clear();
  const int count = static_cast<int>(capacities.size());
  if (count == 0 || usages.size() != capacities.size()) {
    congestions.clear();
    overflows.clear();
    return true;
  }

  int device_count = 0;
  cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    if (status == cudaSuccess) {
      error = "no CUDA device available";
    } else {
      error = std::string("cudaGetDeviceCount: ") + cudaGetErrorString(status);
    }
    return false;
  }

  congestions.resize(capacities.size());
  overflows.resize(capacities.size());

  float* d_capacities = nullptr;
  float* d_usages = nullptr;
  float* d_congestions = nullptr;
  float* d_overflows = nullptr;
  const size_t bytes = capacities.size() * sizeof(float);

  if (setCudaError(cudaMalloc(&d_capacities, bytes), "cudaMalloc capacities", error)
      || setCudaError(cudaMalloc(&d_usages, bytes), "cudaMalloc usages", error)
      || setCudaError(cudaMalloc(&d_congestions, bytes),
                      "cudaMalloc congestions",
                      error)
      || setCudaError(cudaMalloc(&d_overflows, bytes),
                      "cudaMalloc overflows",
                      error)
      || setCudaError(cudaMemcpy(d_capacities,
                                 capacities.data(),
                                 bytes,
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy capacities",
                      error)
      || setCudaError(cudaMemcpy(
                          d_usages, usages.data(), bytes, cudaMemcpyHostToDevice),
                      "cudaMemcpy usages",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_congestions);
    cudaFree(d_overflows);
    return false;
  }

  constexpr int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  computeOverflowKernel<<<blocks, threads>>>(
      d_capacities, d_usages, d_congestions, d_overflows, count);

  if (setCudaError(cudaGetLastError(), "computeOverflowKernel", error)
      || setCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize", error)
      || setCudaError(cudaMemcpy(congestions.data(),
                                 d_congestions,
                                 bytes,
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy congestions",
                      error)
      || setCudaError(cudaMemcpy(
                          overflows.data(), d_overflows, bytes, cudaMemcpyDeviceToHost),
                      "cudaMemcpy overflows",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_congestions);
    cudaFree(d_overflows);
    return false;
  }

  cudaFree(d_capacities);
  cudaFree(d_usages);
  cudaFree(d_congestions);
  cudaFree(d_overflows);
  return true;
}

bool computeOverflowSummaryCuda(const std::vector<float>& capacities,
                                const std::vector<float>& usages,
                                double& total_overflow,
                                float& max_overflow,
                                std::string& error)
{
  error.clear();
  total_overflow = 0.0;
  max_overflow = 0.0F;
  const int count = static_cast<int>(capacities.size());
  if (count == 0 || usages.size() != capacities.size()) {
    return true;
  }

  int device_count = 0;
  cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    if (status == cudaSuccess) {
      error = "no CUDA device available";
    } else {
      error = std::string("cudaGetDeviceCount: ") + cudaGetErrorString(status);
    }
    return false;
  }

  float* d_capacities = nullptr;
  float* d_usages = nullptr;
  double* d_block_sums = nullptr;
  float* d_block_maxes = nullptr;
  const size_t bytes = capacities.size() * sizeof(float);
  constexpr int threads = 256;
  const int blocks = (count + threads - 1) / threads;

  std::vector<double> block_sums(blocks);
  std::vector<float> block_maxes(blocks);

  if (setCudaError(cudaMalloc(&d_capacities, bytes), "cudaMalloc capacities", error)
      || setCudaError(cudaMalloc(&d_usages, bytes), "cudaMalloc usages", error)
      || setCudaError(cudaMalloc(&d_block_sums, blocks * sizeof(double)),
                      "cudaMalloc block sums",
                      error)
      || setCudaError(cudaMalloc(&d_block_maxes, blocks * sizeof(float)),
                      "cudaMalloc block maxes",
                      error)
      || setCudaError(cudaMemcpy(d_capacities,
                                 capacities.data(),
                                 bytes,
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy capacities",
                      error)
      || setCudaError(cudaMemcpy(
                          d_usages, usages.data(), bytes, cudaMemcpyHostToDevice),
                      "cudaMemcpy usages",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_block_sums);
    cudaFree(d_block_maxes);
    return false;
  }

  computeOverflowSummaryKernel<<<blocks, threads>>>(
      d_capacities, d_usages, d_block_sums, d_block_maxes, count);

  if (setCudaError(cudaGetLastError(), "computeOverflowSummaryKernel", error)
      || setCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize", error)
      || setCudaError(cudaMemcpy(block_sums.data(),
                                 d_block_sums,
                                 blocks * sizeof(double),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy block sums",
                      error)
      || setCudaError(cudaMemcpy(block_maxes.data(),
                                 d_block_maxes,
                                 blocks * sizeof(float),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy block maxes",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_block_sums);
    cudaFree(d_block_maxes);
    return false;
  }

  cudaFree(d_capacities);
  cudaFree(d_usages);
  cudaFree(d_block_sums);
  cudaFree(d_block_maxes);

  for (int block = 0; block < blocks; ++block) {
    total_overflow += block_sums[block];
    if (block_maxes[block] > max_overflow) {
      max_overflow = block_maxes[block];
    }
  }
  return true;
}

bool computeRouteOverflowCuda(const std::vector<int>& capacities,
                              const std::vector<double>& usages,
                              int& total_overflow,
                              int& max_overflow,
                              int& total_usage,
                              std::string& error)
{
  error.clear();
  total_overflow = 0;
  max_overflow = 0;
  total_usage = 0;
  const int count = static_cast<int>(capacities.size());
  if (count == 0 || usages.size() != capacities.size()) {
    return true;
  }

  int device_count = 0;
  cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    if (status == cudaSuccess) {
      error = "no CUDA device available";
    } else {
      error = std::string("cudaGetDeviceCount: ") + cudaGetErrorString(status);
    }
    return false;
  }

  int* d_capacities = nullptr;
  double* d_usages = nullptr;
  long long* d_block_overflow_sums = nullptr;
  int* d_block_overflow_maxes = nullptr;
  double* d_block_usage_sums = nullptr;
  const size_t capacity_bytes = capacities.size() * sizeof(int);
  const size_t usage_bytes = usages.size() * sizeof(double);
  constexpr int threads = 256;
  const int blocks = (count + threads - 1) / threads;

  std::vector<long long> block_overflow_sums(blocks);
  std::vector<int> block_overflow_maxes(blocks);
  std::vector<double> block_usage_sums(blocks);

  if (setCudaError(cudaMalloc(&d_capacities, capacity_bytes),
                   "cudaMalloc route capacities",
                   error)
      || setCudaError(cudaMalloc(&d_usages, usage_bytes),
                      "cudaMalloc route usages",
                      error)
      || setCudaError(cudaMalloc(&d_block_overflow_sums,
                                 blocks * sizeof(long long)),
                      "cudaMalloc route overflow sums",
                      error)
      || setCudaError(cudaMalloc(&d_block_overflow_maxes,
                                 blocks * sizeof(int)),
                      "cudaMalloc route overflow maxes",
                      error)
      || setCudaError(cudaMalloc(&d_block_usage_sums,
                                 blocks * sizeof(double)),
                      "cudaMalloc route usage sums",
                      error)
      || setCudaError(cudaMemcpy(d_capacities,
                                 capacities.data(),
                                 capacity_bytes,
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy route capacities",
                      error)
      || setCudaError(cudaMemcpy(d_usages,
                                 usages.data(),
                                 usage_bytes,
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy route usages",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_block_overflow_sums);
    cudaFree(d_block_overflow_maxes);
    cudaFree(d_block_usage_sums);
    return false;
  }

  computeRouteOverflowKernel<<<blocks, threads>>>(d_capacities,
                                                  d_usages,
                                                  d_block_overflow_sums,
                                                  d_block_overflow_maxes,
                                                  d_block_usage_sums,
                                                  count);

  if (setCudaError(cudaGetLastError(), "computeRouteOverflowKernel", error)
      || setCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize", error)
      || setCudaError(cudaMemcpy(block_overflow_sums.data(),
                                 d_block_overflow_sums,
                                 blocks * sizeof(long long),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy route overflow sums",
                      error)
      || setCudaError(cudaMemcpy(block_overflow_maxes.data(),
                                 d_block_overflow_maxes,
                                 blocks * sizeof(int),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy route overflow maxes",
                      error)
      || setCudaError(cudaMemcpy(block_usage_sums.data(),
                                 d_block_usage_sums,
                                 blocks * sizeof(double),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy route usage sums",
                      error)) {
    cudaFree(d_capacities);
    cudaFree(d_usages);
    cudaFree(d_block_overflow_sums);
    cudaFree(d_block_overflow_maxes);
    cudaFree(d_block_usage_sums);
    return false;
  }

  cudaFree(d_capacities);
  cudaFree(d_usages);
  cudaFree(d_block_overflow_sums);
  cudaFree(d_block_overflow_maxes);
  cudaFree(d_block_usage_sums);

  long long overflow_sum = 0;
  double usage_sum = 0.0;
  for (int block = 0; block < blocks; ++block) {
    overflow_sum += block_overflow_sums[block];
    max_overflow = std::max(max_overflow, block_overflow_maxes[block]);
    usage_sum += block_usage_sums[block];
  }
  total_overflow = static_cast<int>(overflow_sum);
  total_usage = static_cast<int>(usage_sum);
  return true;
}

}  // namespace grt
