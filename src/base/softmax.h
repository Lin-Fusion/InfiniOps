#ifndef INFINI_OPS_BASE_SOFTMAX_H_
#define INFINI_OPS_BASE_SOFTMAX_H_

#include <optional>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

class SoftmaxConfig : public Config {
 public:
  enum class Precision { Default, Fp32Recompute };
  explicit SoftmaxConfig(Precision mode = Precision::Default) : mode_(mode) {
    if (mode != Precision::Default && mode != Precision::Fp32Recompute)
      throw std::invalid_argument("Invalid Softmax precision");
  }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<SoftmaxConfig>(*this);
  }
  bool requires_config_aware_provider() const override {
    return mode_ != Precision::Default;
  }
  static Precision PrecisionFrom(const Config* config) {
    const auto* typed = dynamic_cast<const SoftmaxConfig*>(config);
    return typed ? typed->mode_ : Precision::Default;
  }

 private:
  Precision mode_;
};

class Softmax : public Operator<Softmax> {
 public:
  Softmax(const Tensor input, const int64_t dim,
          const std::optional<DataType> dtype, Tensor out)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        input_type_{input.dtype()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        out_type_{out.dtype()},
        dim_{dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim},
        dtype_{dtype},
        ndim_{out.ndim()},
        dim_size_{out.size(dim_)},
        row_count_{dim_size_ == 0 ? 0 : out.numel() / dim_size_},
        device_index_{out.device().index()} {}

  virtual void operator()(const Tensor input, const int64_t dim,
                          const std::optional<DataType> dtype,
                          Tensor out) const = 0;

 protected:
  Tensor::Shape input_shape_;

  Tensor::Strides input_strides_;

  DataType input_type_;

  Tensor::Shape out_shape_;

  Tensor::Strides out_strides_;

  DataType out_type_;

  int64_t dim_{};

  std::optional<DataType> dtype_{};

  Tensor::Size ndim_{0};

  Tensor::Size dim_size_{0};

  Tensor::Size row_count_{0};

  int device_index_{0};
};

template <>
struct CacheKeyBuilder<Softmax> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    const auto mode = SoftmaxConfig::PrecisionFrom(&config);
    if (mode == SoftmaxConfig::Precision::Default) {
      if (config.requires_config_aware_provider())
        throw std::invalid_argument(
            "Expected SoftmaxConfig for non-default policy");
      return detail::CacheKey::Build(config.implementation_index(), args...);
    }
    return detail::CacheKey::Build(config.implementation_index(),
                                   static_cast<int>(mode), args...);
  }
};

}  // namespace infini::ops

#endif
