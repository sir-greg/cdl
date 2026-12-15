#include "rand.h"
#include <aux_tensor.h>
#include <debug_utils.h>
#include <helpers.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void shapeOf(Tensor *tensor, size_t shape[MAX_TENSOR_DIMENSION]) {
  memcpy(shape, tensor->shape, MAX_TENSOR_DIMENSION * sizeof(size_t));
}

void strideOf(Tensor *tensor, size_t stride[MAX_TENSOR_DIMENSION]) {
  memcpy(stride, tensor->stride, MAX_TENSOR_DIMENSION * sizeof(size_t));
}

size_t LenofTensor(const Tensor *tensor) {
  return ArrayProduct(tensor->shape, MAX_TENSOR_DIMENSION);
}

size_t SizeofTensor(const Tensor *tensor) {
  return LenofTensor(tensor) * sizeof(float);
}

void FreeTensor(Tensor *tensor) {
  free(tensor->data);
  free(tensor->grad);
}

void EmptyLike(Tensor *dst, const Tensor *src) {
  memcpy(dst->shape, src->shape, sizeof(size_t) * MAX_TENSOR_DIMENSION);
  memcpy(dst->stride, src->stride, sizeof(size_t) * MAX_TENSOR_DIMENSION);

  const size_t sz = SizeofTensor(dst);
  dst->data = malloc(sz);
  dst->grad = malloc(sz);
}

void CreateEmptyTensor(Tensor *dst, size_t dim, size_t *shape) {
  FillSuffixDefaultOther(dst->shape, MAX_TENSOR_DIMENSION, shape, dim, 1);

  const size_t length =
      ArrayProduct(dst->shape + MAX_TENSOR_DIMENSION - dim, dim);
  FillStrideByShape(dst->shape, MAX_TENSOR_DIMENSION, dst->stride);

  const size_t sz = length * sizeof(float);
  dst->data = malloc(sz);
  dst->grad = malloc(sz);
}

void CreateRandTensor(Tensor *dst, size_t dim, size_t *shape, float mean,
                      float dev) {
  CreateEmptyTensor(dst, dim, shape);
  InitRandTensor(dst, mean, dev);
}

void InitRandTensor(Tensor *dst, float mean, float dev) {
  randn_tensor(dst, mean, dev);
}

void CreateTensor(Tensor *dst, size_t dim, size_t *shape, float *data) {
  CreateEmptyTensor(dst, dim, shape);
  memcpy(dst->data, data, SizeofTensor(dst));
}

void CreateOnes(Tensor *dst, size_t dim, size_t *shape) {
  CreateEmptyTensor(dst, dim, shape);
  FloatFillWith(dst->data, LenofTensor(dst), 1);
}

void CreateZeros(Tensor *dst, size_t dim, size_t *shape) {
  FillSuffixDefaultOther(dst->shape, MAX_TENSOR_DIMENSION, shape, dim, 1);

  const size_t length = ArrayProduct(dst->shape, MAX_TENSOR_DIMENSION);
  FillStrideByShape(dst->shape, MAX_TENSOR_DIMENSION, dst->stride);

  dst->data = calloc(length, sizeof(float));
  dst->grad = calloc(length, sizeof(float));
}

void FillWithData(Tensor *dst, float *data) {
  memcpy(dst->data, data, SizeofTensor(dst));
}

float Item(const Tensor *tensor) { return *tensor->data; }

void ZeroGrad(Tensor *tensor) { memset(tensor->grad, 0, SizeofTensor(tensor)); }

void FillGrad(Tensor *tensor, float value) {
  FloatFillWith(tensor->grad, LenofTensor(tensor), value);
}

void GradUpdate(Tensor *dst, float grad_step) {
  const size_t length = LenofTensor(dst);
  for (size_t i = 0; i < length; ++i) {
    dst->data[i] -= grad_step * dst->grad[i];
  }
}

void SqueezeLastDimensions(Tensor *dst, size_t dim_count) {
  size_t total_shape = 1;
  for (size_t i = 0; i < dim_count; ++i) {
    total_shape *= dst->shape[MAX_TENSOR_DIMENSION - i - 1];
    dst->shape[MAX_TENSOR_DIMENSION - i - 1] = 1;
    dst->stride[MAX_TENSOR_DIMENSION - i - 1] = 1;
  }
  dst->shape[MAX_TENSOR_DIMENSION - dim_count] = total_shape;
}
