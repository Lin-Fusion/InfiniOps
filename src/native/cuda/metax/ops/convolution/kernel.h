#ifndef INFINI_OPS_METAX_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_METAX_CONVOLUTION_KERNEL_H_

#include <mcdnn/mcdnn.h>

#include <climits>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "eager_config.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/convolution/kernel.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kMetax>
    : public CudaConv<Runtime<Device::Type::kMetax>, Convolution> {
  using Base = CudaConv<Runtime<Device::Type::kMetax>, Convolution>;

  static void Check(mcdnnStatus_t status) {
    if (status != MCDNN_STATUS_SUCCESS) {
      throw std::runtime_error(mcdnnGetErrorString(status));
    }
  }

  template <typename T, auto Create, auto Destroy>
  static auto MakeDescriptor() {
    T ptr = nullptr;
    Check(Create(&ptr));
    return std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>(
        ptr, Destroy);
  }

  static bool PackedNHWC(const Tensor& t) {
    if (t.ndim() != 4 || t.dtype() != DataType::kBFloat16) return false;
    int64_t stride = 1;
    for (int i : {1, 3, 2, 0}) {
      const auto n = t.shape()[i];
      if (!n || n > INT_MAX / stride || (n != 1 && t.strides()[i] != stride))
        return false;
      stride *= n;
    }
    return true;
  }

  static auto TensorDescriptor(const Tensor& t) {
    auto desc =
        MakeDescriptor<mcdnnTensorDescriptor_t, mcdnnCreateTensorDescriptor,
                       mcdnnDestroyTensorDescriptor>();
    const auto& s = t.shape();
    Check(mcdnnSetTensor4dDescriptor(desc.get(), MCDNN_TENSOR_NHWC,
                                     MCDNN_DATA_BFLOAT16, s[0], s[1], s[2],
                                     s[3]));
    return desc;
  }

 public:
  using Base::Base;
  using Base::operator();

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias, const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
    const auto& m = this->metadata_;
    // Match the channels-last BF16 cross-correlation used by MetaX PyTorch.
    // Retain the strided device kernel for other layouts and workspace needs.
    // A singleton input channel can be contiguous in both layouts.
    if (EagerConfig::Requested(config_ptr_.get()) &&
        (!input.IsContiguous() || !out.IsContiguous()) && !bias &&
        groups == 1 && !transposed && PackedNHWC(input) && PackedNHWC(weight) &&
        PackedNHWC(out) && m.stride[0] <= INT_MAX && m.stride[1] <= INT_MAX &&
        m.padding[0] <= INT_MAX && m.padding[1] <= INT_MAX &&
        m.dilation[0] <= INT_MAX && m.dilation[1] <= INT_MAX) {
      auto handle = MakeDescriptor<mcdnnHandle_t, mcdnnCreate, mcdnnDestroy>();
      Check(
          mcdnnSetStream(handle.get(), static_cast<mcStream_t>(this->stream_)));
      auto x = TensorDescriptor(input);
      auto y = TensorDescriptor(out);
      auto w =
          MakeDescriptor<mcdnnFilterDescriptor_t, mcdnnCreateFilterDescriptor,
                         mcdnnDestroyFilterDescriptor>();
      const auto& s = weight.shape();
      Check(mcdnnSetFilter4dDescriptor(w.get(), MCDNN_DATA_BFLOAT16,
                                       MCDNN_TENSOR_NHWC, s[0], s[1], s[2],
                                       s[3]));
      auto conv = MakeDescriptor<mcdnnConvolutionDescriptor_t,
                                 mcdnnCreateConvolutionDescriptor,
                                 mcdnnDestroyConvolutionDescriptor>();
      Check(mcdnnSetConvolution2dDescriptor(
          conv.get(), m.padding[0], m.padding[1], m.stride[0], m.stride[1],
          m.dilation[0], m.dilation[1], MCDNN_CROSS_CORRELATION,
          MCDNN_DATA_FLOAT));
      constexpr auto algo = MCDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
      size_t bytes = 0;
      auto status = mcdnnGetConvolutionForwardWorkspaceSize(
          handle.get(), x.get(), w.get(), conv.get(), y.get(), algo, &bytes);
      if (status == MCDNN_STATUS_SUCCESS && bytes == 0) {
        const float alpha = 1.f, beta = 0.f;
        Check(mcdnnConvolutionForward(
            handle.get(), &alpha, x.get(), input.data(), w.get(), weight.data(),
            conv.get(), algo, nullptr, 0, &beta, y.get(), out.data()));
        return;
      }
    }
    Base::operator()(input, weight, bias, stride, padding, dilation, transposed,
                     output_padding, groups, out);
  }
};

}  // namespace infini::ops

#endif
