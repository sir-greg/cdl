#include <rand.h>
#include <stdlib.h>
#include <tensor_basic.h>

void randn_arr(float *dst, unsigned count, float mean, float dev) {
  for (unsigned i = 0; i < count; ++i) {
    dst[i] = randn(mean, dev);
  }
}

void randn_tensor(Tensor *dst, unsigned *shape, float mean, float dev) {
  CreateEmptyTensor(shape, dst);
  dst->data = (float *)malloc(shape[0] * shape[1] * sizeof(float));
  randn_arr(dst->data, shape[0] * shape[1], mean, dev);
}
