#ifndef INFINI_OPS_METAX_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_KERNEL_H_

#include "eager_config.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {
namespace metax_rms_detail {

// Match FP32 square, mean and normalization before applying the BF16 weight.
template <class T>
__global__ void Normalize(const T* x, const T* w, T* y, size_t width, int lanes,
                          float reciprocal, float eps) {
  const size_t row = blockIdx.x;
  x += row * width;
  y += row * width;
  const int lane = threadIdx.x;
  const int vec = width >= 256 && width % 4 == 0 ? 4 : 1;
  __shared__ float partial[512];
  if (lane < lanes) {
    float acc = 0.f;
    for (size_t i = lane * vec; i < width; i += lanes * vec) {
      for (int j = 0; j < vec; ++j) {
        const float v = __bfloat162float(x[i + j]);
        acc += v * v;
      }
    }
    partial[lane] = acc;
  }
  __syncthreads();
  for (int offset = lanes / 2; offset >= 64; offset /= 2) {
    if (lane < offset) partial[lane] += partial[lane + offset];
    __syncthreads();
  }
  for (int step = 1; step < lanes && step < 64; step *= 2) {
    if (lane < lanes && lane < 64 && (lane % (2 * step)) == 0)
      partial[lane] += partial[lane + step];
    __syncthreads();
  }
  if (lane == 0) {
    // A fused multiply-add rounds at a different boundary from mean + eps.
    const float mean = __fmul_rn(partial[0], reciprocal);
    partial[0] = rsqrtf(__fadd_rn(mean, eps));
  }
  __syncthreads();
  for (size_t i = lane; i < width; i += blockDim.x) {
    const float norm = __bfloat162float(x[i]) * partial[0];
    y[i] = __float2bfloat16(norm * __bfloat162float(w[i]));
  }
}

}  // namespace metax_rms_detail

template <>
class Operator<RmsNorm, Device::Type::kMetax>
    : public CudaRmsNorm<Runtime<Device::Type::kMetax>> {
  using Base = CudaRmsNorm<Runtime<Device::Type::kMetax>>;

 public:
  using Base::Base;
  using Base::operator();
  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (!EagerConfig::Requested(config_ptr_.get()) ||
        input.dtype() != DataType::kBFloat16 ||
        weight.dtype() != DataType::kBFloat16 || !input.IsContiguous() ||
        !out.IsContiguous() || !weight.IsContiguous()) {
      return Base::operator()(input, weight, eps, out);
    }
    if (!input.numel()) return;
    // Narrow rows share the reduction budget across more output rows.
    const auto rows = input.numel() / dim_;
    int lanes = 64;
    if (dim_ < 512) {
      if (rows >= 32)
        lanes = 16;
      else if (rows >= 16)
        lanes = 32;
    } else {
      while (lanes < 512 && dim_ >= 8 * lanes && rows < 512 / lanes) lanes *= 2;
    }
    using T = __maca_bfloat16;
    metax_rms_detail::Normalize<T>
        <<<rows, std::max(lanes, 128), 0, static_cast<mcStream_t>(stream_)>>>(
            static_cast<const T*>(input.data()),
            static_cast<const T*>(weight.data()), static_cast<T*>(out.data()),
            dim_, lanes, 1.f / static_cast<float>(dim_), eps);
  }
};

}  // namespace infini::ops

#endif
