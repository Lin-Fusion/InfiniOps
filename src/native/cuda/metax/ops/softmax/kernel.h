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
constexpr unsigned int kWaveSize = 64;
constexpr unsigned kThreads = 512;
constexpr unsigned kVector = 4;

// One vector per thread fills a block. Short or strided rows use the
// generic reduction with the same single-rounding contract.
inline bool UseWideRows(Tensor input, Tensor out, int64_t axis) {
  return input.dtype() == DataType::kBFloat16 && input.numel() &&
         axis + 1 == static_cast<int64_t>(input.ndim()) &&
         input.size(-1) >= kThreads * kVector && input.IsContiguous() &&
         out.IsContiguous();
}
__global__ void WideRows(const BF16* input, BF16* out, size_t rows,
                         size_t width) {
  const size_t row = blockIdx.x + size_t(blockIdx.y) * gridDim.x;
  if (row >= rows) return;
  const unsigned lane = threadIdx.x;
  input += row * width;
  out += row * width;
  __shared__ float scratch[kThreads];
  float local = -INFINITY;
  for (size_t j = lane; j < width; j += kThreads)
    local = fmaxf(local, __bfloat162float(input[j]));
  const float maximum = BlockMax<kThreads>(local);
  if (lane == 0) scratch[0] = maximum;
  __syncthreads();
  const float shift = scratch[0];
  __syncthreads();

  float sum = 0.f;
  for (size_t base = lane * kVector; base < width; base += kThreads * kVector) {
#pragma unroll
    for (unsigned i = 0; i < kVector; ++i) {
      if (base + i < width)
        sum += __expf(__bfloat162float(input[base + i]) - shift);
    }
  }
  scratch[lane] = sum;
  __syncthreads();
  for (unsigned offset = kWaveSize / 2; offset; offset >>= 1) {
    if (lane % kWaveSize < offset) scratch[lane] += scratch[lane + offset];
    __syncthreads();
  }
  if (lane == 0) {
    float total = scratch[0];
    for (unsigned i = kWaveSize; i < kThreads; i += kWaveSize)
      total += scratch[i];
    scratch[0] = __fdividef(1.f, total);
  }
  __syncthreads();
  const float inv = scratch[0];
  for (size_t j = lane; j < width; j += kThreads)
    out[j] = __float2bfloat16(__expf(__bfloat162float(input[j]) - shift) * inv);
}

}  // namespace metax_softmax_detail
template <>
class Operator<Softmax, Device::Type::kMetax>
    : public CudaSoftmax<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaSoftmax<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  static bool supports(const Config& config, Tensor input, int64_t dim,
                       std::optional<DataType> dtype, Tensor out) {
    if (!config.requires_config_aware_provider()) return true;
    const auto rank = static_cast<int64_t>(input.ndim());
    return SoftmaxConfig::PrecisionFrom(&config) ==
               SoftmaxConfig::Precision::Fp32Recompute &&
           (input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat16) &&
           dim >= -rank && dim < rank && input.device() == out.device() &&
           input.shape() == out.shape() && input.dtype() == out.dtype() &&
           (!dtype || *dtype == out.dtype()) && !out.HasBroadcastDim();
  }

  void operator()(const Tensor input, const int64_t dim,
                  const std::optional<DataType> dtype,
                  Tensor out) const override {
    using namespace metax_softmax_detail;
    if (SoftmaxConfig::PrecisionFrom(config_ptr_.get()) ==
        SoftmaxConfig::Precision::Default)
      return Base::operator()(input, dim, dtype, out);
    if (!UseWideRows(input, out, dim_)) return Base::Launch<true>(input, out);
    const unsigned gx = std::min<size_t>(row_count_, 65535);
    const unsigned gy = utils::CeilDiv(row_count_, size_t(gx));
    WideRows<<<dim3(gx, gy), kThreads, 0, static_cast<mcStream_t>(stream_)>>>(
        static_cast<const BF16*>(input.data()), static_cast<BF16*>(out.data()),
        row_count_, dim_size_);
  }
};
}  // namespace infini::ops

#endif
