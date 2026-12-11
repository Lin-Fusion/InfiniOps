#pragma once

#include <cmath>
#include <cstddef>

#include "native/cuda/metax/caster.cuh"

namespace infini::ops::metax_cast_detail {
template <typename InT, typename OutT>
__global__ void Convert(const InT* input, OutT* out, std::size_t first,
                        std::size_t count) {
  const auto local =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local < count)
    out[first + local] =
        Caster<Device::Type::kMetax>::template Cast<OutT>(input[first + local]);
}
}  // namespace infini::ops::metax_cast_detail
