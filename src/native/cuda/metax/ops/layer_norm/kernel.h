#ifndef INFINI_OPS_METAX_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_METAX_LAYER_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/layer_norm/kernel.h"

namespace infini::ops {

template <unsigned int block_size, Device::Type device_type, typename T>
__global__ void MetaxWelfordKernel(const T* input, const T* weight,
                                   const T* bias, T* out,
                                   CudaLayerNormLayout layout, float eps) {
  std::size_t row = blockIdx.x;
  std::size_t input_offset = 0;
  std::size_t out_offset = 0;
  for (unsigned i = layout.rank - 1; i > 0; --i) {
    const unsigned axis = i - 1;
    const std::size_t coordinate = row % layout.shape[axis];
    row /= layout.shape[axis];
    input_offset += coordinate * layout.input_strides[axis];
    out_offset += coordinate * layout.out_strides[axis];
  }

  __shared__ float mean;
  __shared__ float inv_std;

  auto load = [&](std::size_t index) {
    return Caster<device_type>::template Cast<float>(
        input[input_offset + index * layout.input_strides[layout.rank - 1]]);
  };

  {
    // Merge Welford states using their actual sample counts, including
    // partial groups and empty lanes when the row is shorter than a wave.
    __shared__ std::size_t counts[block_size];
    __shared__ float means[block_size];
    __shared__ float moments[block_size];
    const unsigned lane = threadIdx.x;
    const auto start = lane * layout.dim / block_size;
    const auto width = (lane + 1) * layout.dim / block_size - start;
    counts[lane] = width;
    float avg = 0.0f;
    float m2 = 0.0f;
    for (unsigned i = 0; i < width; ++i) {
      const float x = load(start + i);
      const float delta = x - avg;
      avg += delta * (1.0f / (i + 1));
      m2 += delta * (x - avg);
    }
    means[lane] = avg;
    moments[lane] = m2;
    __syncthreads();
    for (unsigned offset = block_size / 2; offset; offset >>= 1) {
      if (lane < offset && counts[lane + offset]) {
        const auto a = counts[lane];
        const auto b = counts[lane + offset];
        const float other = means[lane + offset];
        const float delta = means[lane] - other;
        const float ratio = static_cast<float>(a) / (a + b);
        means[lane] = other + delta * ratio;
        moments[lane] += moments[lane + offset] + delta * delta * ratio * b;
        counts[lane] = a + b;
      }
      __syncthreads();
    }
    if (!lane) {
      mean = means[0];
      inv_std = rsqrtf(moments[0] / layout.dim + eps);
    }
    __syncthreads();
  }

  for (std::size_t d = threadIdx.x; d < layout.dim; d += block_size) {
    const float scale = Caster<device_type>::template Cast<float>(
        weight[d * layout.weight_stride]);
    const float shift = bias ? Caster<device_type>::template Cast<float>(
                                   bias[d * layout.bias_stride])
                             : 0.0f;
    out[out_offset + d * layout.out_strides[layout.rank - 1]] =
        Caster<device_type>::template Cast<T>(
            (load(d) - mean) * inv_std * scale + shift);
  }
}

template <>
class Operator<LayerNorm, Device::Type::kMetax, 0>
    : public CudaLayerNorm<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaLayerNorm<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  using Base::supports;
  static bool supports(const Config& config, Tensor input, Tensor weight,
                       std::optional<Tensor> bias, float eps, Tensor out) {
    return (!config.requires_config_aware_provider() ||
            (LayerNormConfig::ReductionFrom(&config) ==
                 LayerNormConfig::Reduction::Welford &&
             input.dtype() == DataType::kBFloat16)) &&
           Base::supports(input, weight, bias, eps, out);
  }
  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (LayerNormConfig::ReductionFrom(config_ptr_.get()) ==
        LayerNormConfig::Reduction::Default) {
      return Base::operator()(input, weight, bias, eps, out);
    }
    if (!std::equal_to<Tensor>{}(input, input_meta_) ||
        !std::equal_to<Tensor>{}(weight, weight_meta_) ||
        !std::equal_to<Tensor>{}(out, out_meta_) ||
        bias.has_value() != bias_meta_.has_value() ||
        (bias && !std::equal_to<Tensor>{}(*bias, *bias_meta_)) ||
        std::memcmp(&eps, &eps_, sizeof(eps)) ||
        !Base::supports(input, weight, bias, eps, out)) {
      throw std::invalid_argument(
          "LayerNorm metadata, device or alias changed after Make");
    }
    CudaLayerNormLayout layout{};
    std::size_t rows = 1;
    layout.rank = static_cast<unsigned>(input.ndim());
    layout.dim = input.size(-1);
    layout.weight_stride = static_cast<std::size_t>(weight.stride(0));
    layout.bias_stride = bias ? static_cast<std::size_t>(bias->stride(0)) : 0;
    for (std::size_t i = 0; i < input.ndim(); ++i) {
      layout.shape[i] = input.shape()[i];
      layout.input_strides[i] = static_cast<std::size_t>(input.strides()[i]);
      layout.out_strides[i] = static_cast<std::size_t>(out.strides()[i]);
      if (i + 1 < input.ndim()) rows *= input.shape()[i];
    }

    if (!rows) return;
    using T = TypeMapType<Device::Type::kMetax, DataType::kBFloat16>;
    MetaxWelfordKernel<64, Device::Type::kMetax, T>
        <<<static_cast<unsigned>(rows), 64, 0,
           static_cast<mcStream_t>(stream_)>>>(
            static_cast<const T*>(input.data()),
            static_cast<const T*>(weight.data()),
            bias ? static_cast<const T*>(bias->data()) : nullptr,
            static_cast<T*>(out.data()), layout, eps);
  }
};

}  // namespace infini::ops

#endif
