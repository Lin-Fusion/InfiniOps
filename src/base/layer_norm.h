#ifndef INFINI_OPS_BASE_LAYER_NORM_H_
#define INFINI_OPS_BASE_LAYER_NORM_H_

#include <functional>
#include <optional>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Inference LayerNorm over the last dimension. The legacy Core training
// intermediates are deliberately not part of this operator's outputs.
class LayerNormConfig : public Config {
 public:
  enum class Reduction { Default, Welford };
  explicit LayerNormConfig(Reduction mode = Reduction::Default) : mode_(mode) {
    if (mode != Reduction::Default && mode != Reduction::Welford)
      throw std::invalid_argument("Invalid LayerNorm reduction");
  }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<LayerNormConfig>(*this);
  }
  bool requires_config_aware_provider() const override {
    return mode_ != Reduction::Default;
  }
  static Reduction ReductionFrom(const Config* config) {
    const auto* typed = dynamic_cast<const LayerNormConfig*>(config);
    return typed ? typed->mode_ : Reduction::Default;
  }

 private:
  Reduction mode_;
};

class LayerNorm : public Operator<LayerNorm> {
 public:
  static constexpr bool kAutomaticDefault = true;

  LayerNorm(const Tensor input, const Tensor weight,
            const std::optional<Tensor> bias, float eps, Tensor out)
      : input_meta_{input},
        weight_meta_{weight},
        bias_meta_{bias},
        out_meta_{out},
        device_{input.device()},
        eps_{eps} {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          const std::optional<Tensor> bias, float eps,
                          Tensor out) const = 0;

 protected:
  const Tensor input_meta_, weight_meta_;
  const std::optional<Tensor> bias_meta_;
  const Tensor out_meta_;
  Device device_;
  float eps_;
};

template <>
struct CacheKeyBuilder<LayerNorm> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    const auto mode = LayerNormConfig::ReductionFrom(&config);
    if (mode == LayerNormConfig::Reduction::Default) {
      if (config.requires_config_aware_provider())
        throw std::invalid_argument(
            "Expected LayerNormConfig for non-default policy");
      return detail::CacheKey::Build(config.implementation_index(), args...);
    }
    return detail::CacheKey::Build(config.implementation_index(),
                                   static_cast<int>(mode), args...);
  }
};

}  // namespace infini::ops

#endif
