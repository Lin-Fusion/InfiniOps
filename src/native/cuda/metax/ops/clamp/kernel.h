#ifndef INFINI_OPS_METAX_CLAMP_KERNEL_H_
#define INFINI_OPS_METAX_CLAMP_KERNEL_H_

#include <cmath>
#include <stdexcept>

#include "base/clamp.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/ops/clamp/kernel.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kMetax, 0> : public Clamp {
 public:
  using Clamp::Clamp;
  static bool supports(Tensor x, std::optional<double> lo,
                       std::optional<double> hi, Tensor out) {
    return (lo || hi) && Valid(x, out);
  }
  static bool supports(Tensor x, std::optional<Tensor> lo,
                       std::optional<Tensor> hi, Tensor out) {
    auto scalar = [&](const std::optional<Tensor>& bound) {
      return !bound || (bound->numel() == 1 && bound->dtype() == x.dtype() &&
                        bound->device() == x.device());
    };
    return (lo || hi) && Valid(x, out) && scalar(lo) && scalar(hi);
  }
  void operator()(Tensor x, std::optional<double> lo, std::optional<double> hi,
                  Tensor out) const override {
    if (!supports(x, lo, hi, out))
      throw std::invalid_argument("unsupported MetaX clamp");
    Launch(x, nullptr, nullptr, lo.value_or(-INFINITY), hi.value_or(INFINITY),
           out);
  }
  void operator()(Tensor x, std::optional<Tensor> lo, std::optional<Tensor> hi,
                  Tensor out) const override {
    if (!supports(x, lo, hi, out))
      throw std::invalid_argument("unsupported MetaX clamp bounds");
    Launch(x, lo ? lo->data() : nullptr, hi ? hi->data() : nullptr, -INFINITY,
           INFINITY, out);
  }

 private:
  static bool Valid(Tensor x, Tensor out) {
    return x.device().type() == Device::Type::kMetax &&
           x.device() == out.device() && x.shape() == out.shape() &&
           x.dtype() == out.dtype() &&
           (x.dtype() == DataType::kFloat32 ||
            x.dtype() == DataType::kBFloat16) &&
           x.IsContiguous() && out.IsContiguous();
  }
  void Launch(Tensor x, const void* lo, const void* hi, float min_value,
              float max_value, Tensor out) const {
    if (!x.numel()) return;
    DispatchFunc<List<DataType::kFloat32, DataType::kBFloat16>>(
        {static_cast<int64_t>(x.dtype())},
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMetax, ListGet<0>(tag)>;
          const auto blocks =
              std::min<std::size_t>((x.numel() + 255) / 256, 65535);
          metax_clamp::
              Apply<<<blocks, 256, 0, static_cast<mcStream_t>(stream_)>>>(
                  reinterpret_cast<const T*>(x.data()),
                  static_cast<const T*>(lo), static_cast<const T*>(hi),
                  min_value, max_value, reinterpret_cast<T*>(out.data()),
                  x.numel());
          if (mcGetLastError() != mcSuccess)
            throw std::runtime_error("MetaX clamp launch failed");
        },
        "MetaX clamp");
  }
};
}  // namespace infini::ops
#endif
