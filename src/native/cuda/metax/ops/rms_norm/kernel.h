#ifndef INFINI_OPS_METAX_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

namespace metax_rms_detail {
using BF16 = TypeMapType<Device::Type::kMetax, DataType::kBFloat16>;
using Convert = Caster<Device::Type::kMetax>;

// Match the C550 eager FP32 mean reduction for BF16 activations. Each
// lane consumes adjacent values in order before the pairwise lane sums.
template <unsigned int Width, unsigned int Pack>
__global__ void Normalize(const BF16* x, const BF16* w, BF16* out, size_t dim,
                          size_t heads, int64_t xb, int64_t xh, int64_t yb,
                          int64_t yh, float inv_dim, float eps) {
  const size_t batch = blockIdx.x / heads, head = blockIdx.x % heads;
  x += batch * xb + head * xh;
  out += batch * yb + head * yh;
  float sum = 0;
  for (size_t i = threadIdx.x * Pack; i < dim; i += Width * Pack) {
    for (unsigned int j = 0; j < Pack; ++j) {
      const float value = Convert::Cast<float>(x[i + j]);
      sum += value * value;
    }
  }
  constexpr auto mask = ~0ULL >> (64 - Width);
  for (unsigned int offset = 1; offset < Width; offset *= 2)
    sum += __shfl_down_sync(mask, sum, offset, Width);
  sum = __shfl_sync(mask, sum, 0, Width);
  // Eager materializes the mean before adding epsilon. Prevent contraction.
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(sum, inv_dim), eps));
  for (size_t i = threadIdx.x; i < dim; i += Width) {
    const float normalized = Convert::Cast<float>(x[i]) * inv;
    out[i] = Convert::Cast<BF16>(normalized * Convert::Cast<float>(w[i]));
  }
}
}  // namespace metax_rms_detail

template <>
class Operator<RmsNorm, Device::Type::kMetax>
    : public CudaRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaRmsNorm<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  using Base::operator();

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (input.dtype() != DataType::kBFloat16 ||
        weight.dtype() != DataType::kBFloat16)
      return Base::operator()(input, weight, eps, out);
    if (!batch_size_ || !nhead_) return;
    if (dim_ <= 128) return Launch<16, 1>(input, weight, eps, out);
    if (dim_ % 4 != 0) return Launch<64, 1>(input, weight, eps, out);
    if (dim_ <= 256) return Launch<16, 4>(input, weight, eps, out);
    Launch<64, 4>(input, weight, eps, out);
  }

 private:
  template <unsigned int Width, unsigned int Pack>
  void Launch(const Tensor input, const Tensor weight, float eps,
              Tensor out) const {
    using metax_rms_detail::BF16;
    metax_rms_detail::Normalize<Width, Pack>
        <<<batch_size_ * nhead_, Width, 0, static_cast<mcStream_t>(stream_)>>>(
            static_cast<const BF16*>(input.data()),
            static_cast<const BF16*>(weight.data()),
            static_cast<BF16*>(out.data()), dim_, nhead_, input_strides_[0],
            input_strides_[1], out_strides_[0], out_strides_[1],
            1.0f / static_cast<float>(dim_), eps);
  }
};

}  // namespace infini::ops

#endif
