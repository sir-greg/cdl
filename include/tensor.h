#pragma once
#include <stdbool.h>
#include <stddef.h>

#define MAX_TENSOR_DIMENSION 4

struct Tensor;

typedef struct Tensor {
  float *data;
  float *grad;
  size_t shape[MAX_TENSOR_DIMENSION];
  size_t stride[MAX_TENSOR_DIMENSION];
} Tensor;

size_t LenofTensor(const Tensor *tensor);
size_t SizeofTensor(const Tensor *tensor);
void FreeTensor(Tensor *tensor);

void CreateTensor(Tensor *dst, size_t dim, size_t *shape, float *data);
void CreateEmptyTensor(Tensor *dst, size_t dim, size_t *shape);

void CreateRandTensor(Tensor* dst, size_t dim, size_t* shape, float mean, float dev);
void InitRandTensor(Tensor* dst, float mean, float dev);

void CreateZeros(Tensor *dst, size_t dim, size_t *shape);
void CreateOnes(Tensor *dst, size_t dim, size_t *shape);
void FillWithData(Tensor* dst, float* data);

void EmptyLike(Tensor *dst, const Tensor *src);
void GradUpdate(Tensor *dst, float grad_step);

float Item(const Tensor *tensor);
void ZeroGrad(Tensor *tensor);
void FillGrad(Tensor *tensor, float value);

void SqueezeLastDimensions(Tensor* dst, size_t dim_count);
