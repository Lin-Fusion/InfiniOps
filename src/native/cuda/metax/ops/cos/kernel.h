#pragma once
#include "base/cos.h"
#include "native/cuda/metax/ops/common/floating_unary.cuh"

namespace infini::ops {
namespace metax_unary {
struct CosFunction {
  __device__ float operator()(float x) const { return cosf(x); }
};
}  // namespace metax_unary

template <>
class Operator<Cos, Device::Type::kMetax, 0>
    : public metax_unary::UnaryProvider<Cos, metax_unary::CosFunction> {
 public:
  using metax_unary::UnaryProvider<Cos,
                                   metax_unary::CosFunction>::UnaryProvider;
};
}  // namespace infini::ops
