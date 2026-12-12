#include <cassert>
#include <functional>
#include <stdexcept>

#include "base/convolution.h"
#include "base/layer_norm.h"
#include "base/rms_norm.h"
#include "base/softmax.h"

#ifdef NDEBUG
#error "Run policy tests with assertions enabled"
#endif

using namespace infini::ops;

template <class Op, class Policy, class Mode>
void CheckPolicy(Mode mode) {
  Policy defaults;
  Policy requested{mode};
  requested.set_implementation_index(Config::kAutomaticImplementation);
  const auto clone = requested.Clone();
  assert(dynamic_cast<const Policy*>(clone.get()));
  assert(!defaults.requires_config_aware_provider());
  assert(requested.requires_config_aware_provider());
  assert(clone->requires_config_aware_provider());
  assert(clone->implementation_index() == Config::kAutomaticImplementation);
  defaults.set_implementation_index(Config::kAutomaticImplementation);
  const CacheKeyBuilder<Op> key;
  const std::equal_to<detail::CacheKey> equal;
  assert(equal(key(defaults, 42), key(Config::Automatic(), 42)));
  assert(equal(key(requested, 42), key(*clone, 42)));
  assert(!equal(key(defaults, 42), key(*clone, 42)));
  struct Unsupported : Config {
    bool requires_config_aware_provider() const override { return true; }
  };
  try {
    key(Unsupported{}, 42);
    assert(false);
  } catch (const std::invalid_argument&) {
  }
  try {
    Policy invalid{static_cast<Mode>(-1)};
    assert(false);
  } catch (const std::invalid_argument&) {
  }
}

int main() {
  CheckPolicy<RmsNorm, RmsNormConfig>(RmsNormConfig::Reduction::StableFp32);
  CheckPolicy<LayerNorm, LayerNormConfig>(LayerNormConfig::Reduction::Welford);
  CheckPolicy<Softmax, SoftmaxConfig>(SoftmaxConfig::Precision::Fp32Recompute);
  CheckPolicy<Convolution, ConvolutionConfig>(
      ConvolutionConfig::Algorithm::ImplicitPrecompGemm);
}
