#pragma once
#include "base/sin.h"
#include "native/cuda/metax/ops/common/floating_unary.cuh"

namespace infini::ops {
namespace metax_unary {
struct SinFunction {
  __device__ float operator()(float x) const { return sinf(x); }
};
}  // namespace metax_unary

template <>
class Operator<Sin, Device::Type::kMetax, 0>
    : public metax_unary::UnaryProvider<Sin, metax_unary::SinFunction> {
 public:
  using metax_unary::UnaryProvider<Sin,
                                   metax_unary::SinFunction>::UnaryProvider;
};
}  // namespace infini::ops
