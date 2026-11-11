#include <rand.h>
#include <stdlib.h>
#include <tensor_basic.h>

void randn_arr(float *dst, unsigned count, float mean, float dev) {
  for (unsigned i = 0; i < count; ++i) {
    dst[i] = randn(mean, dev);
  }
}

void init_randn_tensor(Tensor *dst, unsigned *shape, float mean, float dev) {
  CreateEmptyTensor(shape, dst);
  randn_arr(dst->data, shape[0] * shape[1], mean, dev);
}

void randn_tensor(Tensor *dst, float mean, float dev) {
  randn_arr(dst->data, dst->shape[0] * dst->shape[1], mean, dev);
}
