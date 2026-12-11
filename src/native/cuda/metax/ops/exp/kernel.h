#pragma once
#include "base/exp.h"
#include "native/cuda/metax/ops/common/floating_unary.cuh"

namespace infini::ops {
namespace metax_unary {
struct ExpFunction {
  __device__ float operator()(float x) const { return expf(x); }
};
}  // namespace metax_unary

template <>
class Operator<Exp, Device::Type::kMetax, 0>
    : public metax_unary::UnaryProvider<Exp, metax_unary::ExpFunction> {
 public:
  using metax_unary::UnaryProvider<Exp,
                                   metax_unary::ExpFunction>::UnaryProvider;
};
}  // namespace infini::ops
