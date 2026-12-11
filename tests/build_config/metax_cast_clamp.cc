// Run against the installed Torch-free MetaX provider.
#ifdef NDEBUG
#error "Compile the provider test with assertions enabled."
#endif
#include <infini/ops.h>
#include <mcr/mc_runtime.h>

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <optional>

#include "base/cast.h"
#include "base/clamp.h"

int main() {
  using namespace infini::ops;
  const Device device{Device::Type::kMetax, 0};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::array<float, 8> values{-4.f, -2.f, -0.f, 1.f, 3.f, nan, -2.f, 2.f};
  void* storage = nullptr;
  assert(mcMalloc(&storage, 128) == mcSuccess);
  assert(mcMemcpy(storage, values.data(), sizeof(values),
                  mcMemcpyHostToDevice) == mcSuccess);
  auto* data = static_cast<char*>(storage);
  Tensor x{data, {6}, DataType::kFloat32, device};
  Tensor y{data + 32, {6}, DataType::kBFloat16, device};
  Tensor low{data + 24, {}, DataType::kFloat32, device};
  Tensor high{data + 28, {}, DataType::kFloat32, device};
  auto check = [&](float first, float last) {
    std::array<float, 6> output;
    assert(mcMemcpy(output.data(), data, 24, mcMemcpyDeviceToHost) ==
           mcSuccess);
    assert(output[0] == first && output[4] == last && std::isnan(output[5]));
  };
  assert(!Clamp::CanMake(Clamp::DefaultConfig(device.type()), x,
                         std::optional<Tensor>{x}, std::optional<Tensor>{high},
                         x));
  assert(!Clamp::CanMake(Clamp::DefaultConfig(device.type()), x,
                         std::optional<double>{}, std::optional<double>{}, x));
  Cast::Call(x, y);
  Cast::Call(y, x);
  check(-4.f, 3.f);
  Clamp::Call(x, std::optional<Tensor>{low}, std::optional<Tensor>{high}, x);
  check(-2.f, 2.f);
  Clamp::Call(x, std::optional<double>{1.}, std::optional<double>{-1.}, x);
  check(-1.f, -1.f);
  assert(mcFree(data) == mcSuccess);
}
