#include <algorithm>
#include <random>

static std::mt19937 rng{std::random_device{}()};

extern "C" {
float randn(float mean, float dev) {
  return std::normal_distribution<float>(mean, dev)(rng);
}

int64_t rand_whole_uniform(int64_t left, int64_t right) {
  return std::uniform_int_distribution<int64_t>(left, right)(rng);
}

void permute_array(size_t *array, const size_t length) {
  std::shuffle(array, array + length, rng);
}
}
