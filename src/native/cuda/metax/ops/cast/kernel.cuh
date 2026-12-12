#pragma once

#include <cmath>
#include <cstddef>

#include "native/cuda/metax/caster.cuh"

namespace infini::ops::metax_cast_detail {
struct Layout {
  static constexpr std::size_t kMaxRank = 16;
  std::size_t rank{};
  std::size_t shape[kMaxRank]{};
  std::size_t input[kMaxRank]{};
  std::size_t output[kMaxRank]{};
};

template <typename InT, typename OutT>
__global__ void ConvertStrided(const InT* input, OutT* out, std::size_t first,
                               std::size_t count, Layout layout) {
  const auto local =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local >= count) return;
  std::size_t index = first + local;
  std::size_t src = 0, dst = 0;
  for (std::size_t d = layout.rank; d-- > 0;) {
    const auto pos = index % layout.shape[d];
    index /= layout.shape[d];
    src += pos * layout.input[d];
    dst += pos * layout.output[d];
  }
  out[dst] = Caster<Device::Type::kMetax>::template Cast<OutT>(input[src]);
}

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
