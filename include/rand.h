#pragma once
#include <stdint.h>
#include <tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

float randn(float mean, float dev);
int64_t rand_whole_uniform(int64_t left, int64_t right);
void permute_array(size_t *array, const size_t length);

#ifdef __cplusplus
}
#endif

void randn_arr(float *dst, size_t count, float mean, float dev);
void init_randn_tensor(Tensor *dst, size_t dim, size_t *shape, float mean,
                       float dev);
void randn_tensor(Tensor *dst, float mean, float dev);
