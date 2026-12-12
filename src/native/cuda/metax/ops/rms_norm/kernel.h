#ifndef INFINI_OPS_METAX_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {
namespace metax_rms_detail {

constexpr int kMaxThreads = 512;
__host__ __device__ inline int VectorWidth(size_t width) {
  return width % 4 == 0 ? 4 : 1;
}

// Match FP32 square, mean and normalization before applying the BF16 weight.
template <class T>
__global__ void Normalize(const T* x, const T* w, T* y, size_t width, int lanes,
                          float reciprocal, float eps) {
  const size_t row = blockIdx.x;
  x += row * width;
  y += row * width;
  const int lane = threadIdx.x;
  const int vec = VectorWidth(width);
  __shared__ float partial[kMaxThreads];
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
  using Base::supports;
  static bool supports(const Config& config, Tensor input, Tensor weight,
                       float eps, Tensor out) {
    if (!config.requires_config_aware_provider())
      return Base::supports(input, weight, eps, out);
    return RmsNormConfig::ReductionFrom(&config) ==
               RmsNormConfig::Reduction::StableFp32 &&
           RmsNorm::Valid(input, weight, out) &&
           input.dtype() == DataType::kBFloat16 &&
           weight.dtype() == input.dtype() && input.IsContiguous() &&
           weight.IsContiguous() && out.IsContiguous();
  }
  static bool supports(const Config& config, Tensor input, Tensor weight,
                       Tensor out) {
    return supports(config, input, weight, 1e-6f, out);
  }
  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (RmsNormConfig::ReductionFrom(config_ptr_.get()) ==
        RmsNormConfig::Reduction::Default)
      return Base::operator()(input, weight, eps, out);
    if (!input.numel()) return;
    const auto rows = input.numel() / dim_;
    // A power-of-two number of waves covers one row. Keep the tree
    // independent of the number of rows, including single-token calls.
    constexpr int wave = 64;
    int lanes = wave;
    while (lanes < metax_rms_detail::kMaxThreads &&
           lanes * metax_rms_detail::VectorWidth(dim_) < dim_)
      lanes *= 2;
    using T = __maca_bfloat16;
    metax_rms_detail::Normalize<T>
        <<<rows, lanes, 0, static_cast<mcStream_t>(stream_)>>>(
            static_cast<const T*>(input.data()),
            static_cast<const T*>(weight.data()), static_cast<T*>(out.data()),
            dim_, lanes, 1.f / static_cast<float>(dim_), eps);
  }
};

}  // namespace infini::ops

#endif
