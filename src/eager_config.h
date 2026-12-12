#pragma once
#include "operator.h"

namespace infini::ops {
// Prefer eager framework rounding and reduction order where available.
// Providers without a matching kernel keep their native implementation.
class EagerConfig final : public Config {
 public:
  explicit EagerConfig(bool enabled = true) : enabled_(enabled) {}
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<EagerConfig>(*this);
  }
  static bool Requested(const Config* config) {
    auto* eager = dynamic_cast<const EagerConfig*>(config);
    return eager && eager->enabled_;
  }

 private:
  bool enabled_;
};
struct EagerCacheKeyBuilder {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    if (!EagerConfig::Requested(&config))
      return detail::CacheKey::Build(config.implementation_index(), args...);
    return detail::CacheKey::Build(config.implementation_index(), true,
                                   args...);
  }
};
}  // namespace infini::ops
