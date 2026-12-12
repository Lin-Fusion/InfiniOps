#ifndef INFINI_OPS_METAX_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_METAX_CONVOLUTION_KERNEL_H_

#include <mcdnn/mcdnn.h>

#include <climits>
#include <memory>
#include <stdexcept>
#include <type_traits>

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
    if (t.ndim() != 4 || t.strides().size() != 4 ||
        t.dtype() != DataType::kBFloat16)
      return false;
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

  template <typename T, auto Destroy>
  using Descriptor =
      std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>;

  static constexpr auto kAlgorithm =
      MCDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  Descriptor<mcdnnHandle_t, mcdnnDestroy> handle_{nullptr, mcdnnDestroy};
  Descriptor<mcdnnTensorDescriptor_t, mcdnnDestroyTensorDescriptor> x_{
      nullptr, mcdnnDestroyTensorDescriptor},
      y_{nullptr, mcdnnDestroyTensorDescriptor};
  Descriptor<mcdnnFilterDescriptor_t, mcdnnDestroyFilterDescriptor> w_{
      nullptr, mcdnnDestroyFilterDescriptor};
  Descriptor<mcdnnConvolutionDescriptor_t, mcdnnDestroyConvolutionDescriptor>
      conv_{nullptr, mcdnnDestroyConvolutionDescriptor};

 public:
  using Base::Base;
  using Base::operator();

  static bool supports(const Config& config, Tensor input, Tensor weight,
                       std::optional<Tensor> bias,
                       const std::vector<int64_t>& stride,
                       const std::vector<int64_t>& padding,
                       const std::vector<int64_t>& dilation, bool transposed,
                       const std::vector<int64_t>& output_padding,
                       int64_t groups, Tensor out) {
    if (!config.requires_config_aware_provider()) return true;
    if (ConvolutionConfig::AlgorithmFrom(&config) !=
            ConvolutionConfig::Algorithm::ImplicitPrecompGemm ||
        bias || groups != 1 || transposed || !PackedNHWC(input) ||
        !PackedNHWC(weight) || !PackedNHWC(out) ||
        (input.IsContiguous() && out.IsContiguous()) ||
        input.device() != weight.device() || input.device() != out.device() ||
        input.size(1) != weight.size(1) || input.size(0) != out.size(0) ||
        weight.size(0) != out.size(1) || stride.size() != 2 ||
        padding.size() != 2 || dilation.size() != 2 ||
        output_padding.size() != 2)
      return false;
    for (int i = 0; i < 2; ++i) {
      if (stride[i] <= 0 || stride[i] > INT_MAX || padding[i] < 0 ||
          padding[i] > INT_MAX || dilation[i] <= 0 || dilation[i] > INT_MAX ||
          output_padding[i])
        return false;
      const int64_t extent =
          static_cast<int64_t>(input.size(i + 2)) + 2 * padding[i] -
          dilation[i] * (static_cast<int64_t>(weight.size(i + 2)) - 1) - 1;
      if (extent < 0 ||
          extent / stride[i] + 1 != static_cast<int64_t>(out.size(i + 2)))
        return false;
    }
    return true;
  }

  Operator(const Config& config, Tensor input, Tensor weight,
           std::optional<Tensor> bias, const std::vector<int64_t>& stride,
           const std::vector<int64_t>& padding,
           const std::vector<int64_t>& dilation, bool transposed,
           const std::vector<int64_t>& output_padding, int64_t groups,
           Tensor out)
      : Base(input, weight, bias, stride, padding, dilation, transposed,
             output_padding, groups, out) {
    if (!config.requires_config_aware_provider()) return;

    // CanMake only checks metadata. Vendor failures during Make are fatal.
    handle_ = MakeDescriptor<mcdnnHandle_t, mcdnnCreate, mcdnnDestroy>();
    x_ = TensorDescriptor(input);
    y_ = TensorDescriptor(out);
    w_ = MakeDescriptor<mcdnnFilterDescriptor_t, mcdnnCreateFilterDescriptor,
                        mcdnnDestroyFilterDescriptor>();
    const auto& s = weight.shape();
    Check(mcdnnSetFilter4dDescriptor(w_.get(), MCDNN_DATA_BFLOAT16,
                                     MCDNN_TENSOR_NHWC, s[0], s[1], s[2],
                                     s[3]));
    conv_ = MakeDescriptor<mcdnnConvolutionDescriptor_t,
                           mcdnnCreateConvolutionDescriptor,
                           mcdnnDestroyConvolutionDescriptor>();
    Check(mcdnnSetConvolution2dDescriptor(
        conv_.get(), padding[0], padding[1], stride[0], stride[1], dilation[0],
        dilation[1], MCDNN_CROSS_CORRELATION, MCDNN_DATA_FLOAT));
    size_t bytes = 0;
    Check(mcdnnGetConvolutionForwardWorkspaceSize(
        handle_.get(), x_.get(), w_.get(), conv_.get(), y_.get(), kAlgorithm,
        &bytes));
    if (bytes != 0)
      throw std::runtime_error(
          "Requested convolution algorithm unavailable without workspace");
  }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias, const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
    if (!handle_) {
      return Base::operator()(input, weight, bias, stride, padding, dilation,
                              transposed, output_padding, groups, out);
    }
    Check(mcdnnSetStream(handle_.get(), static_cast<mcStream_t>(stream_)));
    const float alpha = 1.f, beta = 0.f;
    Check(mcdnnConvolutionForward(
        handle_.get(), &alpha, x_.get(), input.data(), w_.get(), weight.data(),
        conv_.get(), kAlgorithm, nullptr, 0, &beta, y_.get(), out.data()));
  }
};
}  // namespace infini::ops
#endif
