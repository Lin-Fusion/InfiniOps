#ifndef INFINI_OPS_METAX_SOFTMAX_KERNEL_H_
#define INFINI_OPS_METAX_SOFTMAX_KERNEL_H_

#include <cmath>
#include <cstdint>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/softmax/kernel.h"

namespace infini::ops {
namespace metax_softmax_detail {
using BF16 = TypeMapType<Device::Type::kMetax, DataType::kBFloat16>;
using Convert = Caster<Device::Type::kMetax>;
constexpr unsigned int kWaveSize = 64;
constexpr unsigned int kRowsPerBlock = 1024 / kWaveSize;

// A wave owns the row. Empty lanes contribute zero to the denominator.
__global__ void WaveSoftmax(const BF16* in, BF16* out, unsigned int n) {
  const size_t base =
      (static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y) * n;
  const unsigned int lane = threadIdx.x;
  float high = -INFINITY;
  float v[8];
  for (int i = 0; i < 8; ++i) {
    const unsigned int j = lane + i * kWaveSize;
    v[i] = j < n ? Convert::Cast<float>(in[base + j]) : -INFINITY;
    high = fmaxf(high, v[i]);
  }
  high = __reduce_max_sync(UINT64_MAX, high);
  float sum = 0;
  for (int i = 0; i < 8; ++i) {
    v[i] = __expf(v[i] - high);
    sum += v[i];
  }
  if (n <= 32) {
    for (int d = 16; d > 0; d /= 2)
      sum += __shfl_xor_sync(UINT64_MAX, sum, d, 32);
  } else {
    sum = __reduce_add_sync(UINT64_MAX, sum);
  }
  const float inv = __builtin_mxc_rcpf(sum);
  for (int i = 0; i < 8; ++i) {
    const unsigned int j = lane + i * kWaveSize;
    if (j < n) out[base + j] = Convert::Cast<BF16>(v[i] * inv);
  }
}
}  // namespace metax_softmax_detail
template <>
class Operator<Softmax, Device::Type::kMetax>
    : public CudaSoftmax<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaSoftmax<Runtime<Device::Type::kMetax>>;
  using Base::Base;

  void operator()(const Tensor input, const int64_t dim,
                  const std::optional<DataType> dtype,
                  Tensor out) const override {
    using namespace metax_softmax_detail;
    // One wave per row for full blocks. Leave incomplete blocks
    // on the block kernel to expose more parallelism per row.
    if (input_type_ == DataType::kBFloat16 &&
        dim_ + 1 == static_cast<int64_t>(ndim_) && dim_size_ &&
        dim_size_ <= 512 && input.IsContiguous() && out.IsContiguous() &&
        row_count_ && row_count_ % kRowsPerBlock == 0 &&
        row_count_ / kRowsPerBlock <= 65535) {
      WaveSoftmax<<<row_count_ / kRowsPerBlock, dim3(kWaveSize, kRowsPerBlock),
                    0, static_cast<mcStream_t>(stream_)>>>(
          static_cast<const BF16*>(input.data()),
          static_cast<BF16*>(out.data()), dim_size_);
    } else {
      Base::operator()(input, dim, dtype, out);
    }
  }
};
}  // namespace infini::ops

#endif
