#include <random>

static std::mt19937 rng{std::random_device{}()};

extern "C" {
float randn(float mean, float dev) {
  return std::normal_distribution<float>(mean, dev)(rng);
}
}


