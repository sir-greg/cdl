#pragma once
#include <tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

float randn(float mean, float dev);

#ifdef __cplusplus
}
#endif

void randn_arr(float* dst, size_t count, float mean, float dev);
void init_randn_tensor(Tensor* dst, size_t dim, size_t* shape, float mean, float dev);
void randn_tensor(Tensor* dst, float mean, float dev);
