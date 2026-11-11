#pragma once
#include <tensor_basic.h>

#ifdef __cplusplus
extern "C" {
#endif

float randn(float mean, float dev);

#ifdef __cplusplus
}
#endif

void randn_arr(float* dst, unsigned count, float mean, float dev);
void init_randn_tensor(Tensor* dst, unsigned* shape, float mean, float dev);
void randn_tensor(Tensor* dst, float mean, float dev);
