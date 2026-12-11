// Exercise the installed native provider without the Torch dispatcher.
#ifdef NDEBUG
#error "Compile this provider test with assertions enabled."
#endif
#include <infini/ops.h>
#include <mcr/mc_runtime.h>

#include <array>
#include <cassert>
#include <cmath>

#include "base/cast.h"
#include "base/cos.h"
#include "base/exp.h"
#include "base/pow.h"
#include "base/sin.h"
#include "base/softplus.h"

int main() {
  using namespace infini::ops;
  const Device device{Device::Type::kMetax, 0};
  const std::array<float, 8> values{-3, -1, 0, 0.5f, 1, 4, 20, 22};
  void* storage = nullptr;
  assert(mcMalloc(&storage, 128) == mcSuccess);
  auto* bytes = static_cast<char*>(storage);
  Tensor x{bytes, {8}, DataType::kFloat32, device};
  Tensor y{bytes + 32, {8}, DataType::kFloat32, device};
  Tensor bf{bytes + 64, {8}, DataType::kBFloat16, device};
  Tensor bf_out{bytes + 80, {8}, DataType::kBFloat16, device};
  assert(mcMemcpy(bytes, values.data(), 32, mcMemcpyHostToDevice) == mcSuccess);
  auto check = [&](auto reference, float tol) {
    std::array<float, 8> out{};
    assert(mcMemcpy(out.data(), bytes + 32, 32, mcMemcpyDeviceToHost) ==
           mcSuccess);
    for (size_t i = 0; i < out.size(); ++i) {
      const float want = reference(values[i]);
      assert(std::abs(want - out[i]) <= tol * std::max(1.f, std::abs(want)));
    }
  };
  auto softplus = [](float x) {
    return 2 * x > 4 ? x : std::log1p(std::exp(2 * x)) / 2;
  };
  Sin::Call(x, y);
  check([](float x) { return std::sin(x); }, 1e-6f);
  Cos::Call(x, y);
  check([](float x) { return std::cos(x); }, 1e-6f);
  Exp::Call(x, y);
  check([](float x) { return std::exp(x); }, 1e-6f);
  Softplus::Call(x, 2., 4., y);
  check(softplus, 1e-6f);
  Pow::Call(x, 2., y);
  check([](float x) { return x * x; }, 1e-6f);
  Pow::Call(x, x, y);
  check([](float x) { return std::pow(x, x); }, 1e-6f);
  Cast::Call(x, bf);
  Softplus::Call(bf, 2., 4., bf_out);
  Cast::Call(bf_out, y);
  check(softplus, 0.004f);
  assert(!Sin::CanMake(Sin::DefaultConfig(device.type()), x, bf));
  assert(mcFree(storage) == mcSuccess);
}
