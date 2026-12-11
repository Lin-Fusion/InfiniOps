#pragma once
#include "base/pow.h"
#include "native/cuda/metax/ops/common/floating_unary.cuh"

namespace infini::ops {
namespace metax_pow {
struct Scalar {
  float exponent;
  __device__ float operator()(float x) const {
    return exponent == -1.f ? 1.f / x : powf(x, exponent);
  }
};
__global__ void TensorPower(const float* input, const float* exponents,
                            float* output, size_t count) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    output[i] = powf(input[i], exponents[i]);
  }
}
}  // namespace metax_pow

template <>
class Operator<Pow, Device::Type::kMetax, 0> : public Pow {
 public:
  using Pow::Pow;
  static bool supports(Tensor x, double, Tensor out) {
    return x.dtype() == DataType::kFloat32 && metax_unary::Supports(x, out);
  }
  static bool supports(Tensor x, Tensor exponent, Tensor out) {
    return supports(x, 0., out) && metax_unary::Supports(x, exponent);
  }
  static bool supports(Tensor x, Tensor exponent) {
    return supports(x, exponent, x);
  }
  static bool supports(Tensor x, double exponent) {
    return supports(x, exponent, x);
  }
  void operator()(Tensor x, double exponent, Tensor out) const override {
    if (!supports(x, exponent, out))
      throw std::invalid_argument("Unsupported MetaX scalar pow");
    metax_unary::Launch(metax_pow::Scalar{static_cast<float>(exponent)}, x, out,
                        stream_);
  }
  void operator()(Tensor x, Tensor exponent, Tensor out) const override {
    if (!supports(x, exponent, out))
      throw std::invalid_argument("Unsupported MetaX tensor pow");
    if (!x.numel()) return;
    auto blocks = std::min<size_t>(65535, (x.numel() + 255) / 256);
    metax_pow::
        TensorPower<<<blocks, 256, 0, static_cast<mcStream_t>(stream_)>>>(
            reinterpret_cast<const float*>(x.data()),
            reinterpret_cast<const float*>(exponent.data()),
            reinterpret_cast<float*>(out.data()), x.numel());
    if (mcGetLastError() != mcSuccess)
      throw std::runtime_error("MetaX pow launch failed");
  }
  void operator()(Tensor x, double exponent) const override {
    (*this)(x, exponent, x);
  }
  void operator()(Tensor x, Tensor exponent) const override {
    (*this)(x, exponent, x);
  }
};
}  // namespace infini::ops
