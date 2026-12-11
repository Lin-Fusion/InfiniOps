#pragma once
#include "base/softplus.h"
#include "native/cuda/metax/ops/common/floating_unary.cuh"

namespace infini::ops {
namespace metax_unary {
struct SoftplusFunction {
  float beta;
  float threshold;
  __device__ float operator()(float x) const {
    const float z = beta * x;
    if (z > threshold) return x;
    return (fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)))) / beta;
  }
};
}  // namespace metax_unary

template <>
class Operator<Softplus, Device::Type::kMetax, 0> : public Softplus {
 public:
  using Softplus::Softplus;
  static bool supports(Tensor x, double, double, Tensor out) {
    return metax_unary::Supports(x, out);
  }
  void operator()(Tensor x, double beta, double threshold,
                  Tensor out) const override {
    metax_unary::Launch(
        metax_unary::SoftplusFunction{static_cast<float>(beta),
                                      static_cast<float>(threshold)},
        x, out, stream_);
  }
};
}  // namespace infini::ops
