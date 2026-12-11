#pragma once

#include <cmath>
#include <cstddef>

#include "native/cuda/metax/caster.cuh"

namespace infini::ops::metax_clamp {
template <typename T>
__global__ void Apply(const T* input, const T* low, const T* high,
                      float min_value, float max_value, T* output,
                      std::size_t count) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    using Cast = Caster<Device::Type::kMetax>;
    float x = Cast::Cast<float>(input[i]);
    float lo = low ? Cast::Cast<float>(*low) : min_value;
    float hi = high ? Cast::Cast<float>(*high) : max_value;
    if (isnan(lo) || x < lo) x = lo;
    if (isnan(hi) || x > hi) x = hi;
    output[i] = Cast::Cast<T>(x);
  }
}
}  // namespace infini::ops::metax_clamp
