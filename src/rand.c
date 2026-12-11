#include <rand.h>
#include <stdlib.h>
#include <tensor.h>

void randn_arr(float *dst, size_t count, float mean, float dev) {
  for (size_t i = 0; i < count; ++i) {
    dst[i] = randn(mean, dev);
  }
}

void init_randn_tensor(Tensor *dst, size_t dim, size_t *shape, float mean,
                       float dev) {
  CreateEmptyTensor(dst, dim, shape);
  randn_arr(dst->data, LenofTensor(dst), mean, dev);
}

void randn_tensor(Tensor *dst, float mean, float dev) {
  randn_arr(dst->data, LenofTensor(dst), mean, dev);
}
