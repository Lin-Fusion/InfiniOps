#ifndef INFINI_OPS_BASE_CONVOLUTION_H_
#define INFINI_OPS_BASE_CONVOLUTION_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "common/op_utils/conv.h"

namespace infini::ops {

class ConvolutionConfig : public Config {
 public:
  enum class Algorithm { Default, ImplicitPrecompGemm };
  explicit ConvolutionConfig(Algorithm mode = Algorithm::Default)
      : mode_(mode) {
    if (mode != Algorithm::Default && mode != Algorithm::ImplicitPrecompGemm)
      throw std::invalid_argument("Invalid Convolution algorithm");
  }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<ConvolutionConfig>(*this);
  }
  bool requires_config_aware_provider() const override {
    return mode_ != Algorithm::Default;
  }
  static Algorithm AlgorithmFrom(const Config* config) {
    const auto* typed = dynamic_cast<const ConvolutionConfig*>(config);
    return typed ? typed->mode_ : Algorithm::Default;
  }

 private:
  Algorithm mode_;
};

class Convolution : public Operator<Convolution> {
 public:
  Convolution(const Tensor input, const Tensor weight,
              std::optional<Tensor> bias, const std::vector<int64_t> stride,
              const std::vector<int64_t> padding,
              const std::vector<int64_t> dilation, const bool transposed,
              const std::vector<int64_t> output_padding, const int64_t groups,
              Tensor out)
      : metadata_{MakeMetadata(input, weight, bias, stride, padding, dilation,
                               transposed, output_padding, groups, out)} {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          std::optional<Tensor> bias,
                          const std::vector<int64_t> stride,
                          const std::vector<int64_t> padding,
                          const std::vector<int64_t> dilation,
                          const bool transposed,
                          const std::vector<int64_t> output_padding,
                          const int64_t groups, Tensor out) const = 0;

 protected:
  conv_detail::Metadata metadata_;

 private:
  static conv_detail::Metadata MakeMetadata(
      const Tensor input, const Tensor weight, std::optional<Tensor> bias,
      const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
      const std::vector<int64_t>& dilation, const bool transposed,
      const std::vector<int64_t>& output_padding, const int64_t groups,
      Tensor out) {
    assert((input.ndim() >= 3 && input.ndim() <= 5) &&
           "operator `Convolution` currently supports only 1D, 2D, and 3D "
           "inputs");
    assert(!transposed &&
           "operator `Convolution` does not currently support transposed "
           "convolution");
    assert(output_padding.size() + 2 == input.ndim() &&
           "operator `Convolution` `output_padding` has the wrong length");
    assert(std::all_of(output_padding.begin(), output_padding.end(),
                       [](int64_t value) { return value == 0; }) &&
           "operator `Convolution` does not currently support nonzero "
           "`output_padding` values");

    switch (input.ndim()) {
      case 3:
        return conv_detail::MakeMetadata<1>(
            input, weight, bias, stride,
            conv_detail::ResolvePadding<1>(weight, stride, padding, dilation),
            dilation, groups, out);
      case 4:
        return conv_detail::MakeMetadata<2>(
            input, weight, bias, stride,
            conv_detail::ResolvePadding<2>(weight, stride, padding, dilation),
            dilation, groups, out);
      case 5:
        return conv_detail::MakeMetadata<3>(
            input, weight, bias, stride,
            conv_detail::ResolvePadding<3>(weight, stride, padding, dilation),
            dilation, groups, out);
      default:
        return {};
    }
  }
};

template <>
struct CacheKeyBuilder<Convolution> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    const auto mode = ConvolutionConfig::AlgorithmFrom(&config);
    if (mode == ConvolutionConfig::Algorithm::Default) {
      if (config.requires_config_aware_provider())
        throw std::invalid_argument(
            "Expected ConvolutionConfig for non-default policy");
      return detail::CacheKey::Build(config.implementation_index(), args...);
    }
    return detail::CacheKey::Build(config.implementation_index(),
                                   static_cast<int>(mode), args...);
  }
};

}  // namespace infini::ops

#endif
