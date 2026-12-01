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

size_t LenofTensor(Tensor *tensor);
size_t SizeofTensor(Tensor *tensor);
void FreeTensor(Tensor *tensor);
void print(Tensor *tensor);

void CreateTensor(Tensor *dst, size_t dim, size_t *shape, float *data);
void RefTensor(Tensor *dst, Tensor *src);

void CreateEmptyTensor(Tensor *dst, size_t dim, size_t *shape);

void CreateZeros(Tensor *dst, size_t dim, size_t *shape);
void CreateOnes(Tensor *dst, size_t dim, size_t *shape);

void EmptyLike(Tensor *dst, Tensor *src);

void AllocateSlice(Tensor *dst, size_t shape[MAX_TENSOR_DIMENSION],
                   size_t start[MAX_TENSOR_DIMENSION], Tensor *src);

void GradUpdate(Tensor *dst, float grad_step);

float Item(Tensor *tensor);
void ZeroGrad(Tensor *tensor);
void FillGrad(Tensor *tensor, float value);
