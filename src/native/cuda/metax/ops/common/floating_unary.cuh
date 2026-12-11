#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_unary {
inline bool Supports(Tensor x, Tensor out) {
  return x.device().type() == Device::Type::kMetax &&
         x.device() == out.device() && x.shape() == out.shape() &&
         x.dtype() == out.dtype() &&
         (x.dtype() == DataType::kFloat32 ||
          x.dtype() == DataType::kBFloat16) &&
         x.IsContiguous() && out.IsContiguous();
}

template <typename Function, typename T>
__global__ void Apply(Function function, const T* input, T* output,
                      size_t count) {
  using Cast = Caster<Device::Type::kMetax>;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    output[i] = Cast::Cast<T>(function(Cast::Cast<float>(input[i])));
  }
}

template <typename Function>
void Launch(Function function, Tensor x, Tensor out, void* stream) {
  if (!Supports(x, out))
    throw std::invalid_argument(
        "Unsupported MetaX unary tensor layout or dtype");
  if (!x.numel()) return;
  const auto blocks = std::min<size_t>((x.numel() + 255) / 256, 65535);
  DispatchFunc<List<DataType::kFloat32, DataType::kBFloat16>>(
      {static_cast<int64_t>(x.dtype())},
      [&](auto tag) {
        using T = TypeMapType<Device::Type::kMetax, ListGet<0>(tag)>;
        Apply<<<blocks, 256, 0, static_cast<mcStream_t>(stream)>>>(
            function, reinterpret_cast<const T*>(x.data()),
            reinterpret_cast<T*>(out.data()), x.numel());
      },
      "MetaX unary");
  if (mcGetLastError() != mcSuccess)
    throw std::runtime_error("MetaX unary kernel launch failed");
}

template <class Base, class Function>
class UnaryProvider : public Base {
 public:
  using Base::Base;
  static bool supports(Tensor x, Tensor out) { return Supports(x, out); }
  void operator()(Tensor x, Tensor out) const override {
    Launch(Function{}, x, out, this->stream_);
  }
};
}  // namespace infini::ops::metax_unary
