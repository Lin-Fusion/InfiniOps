#ifndef INFINI_OPS_METAX_GEMM_MCBLAS_H_
#define INFINI_OPS_METAX_GEMM_MCBLAS_H_

#include "native/cuda/metax/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMetax>
    : public BlasGemm<Blas<Device::Type::kMetax>, true> {
 public:
  using BlasGemm<Blas<Device::Type::kMetax>, true>::BlasGemm;
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       std::optional<Tensor>, std::optional<float>,
                       std::optional<float>, std::optional<int>,
                       std::optional<int>, Tensor y) {
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }
};

}  // namespace infini::ops

#endif
