#include <aux_tensor.h>
#include <debug_utils.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void shapeOf(Tensor *tensor, unsigned shape[MAX_TENSOR_DIMENSION]) {
  memcpy(shape, tensor->shape, MAX_TENSOR_DIMENSION * sizeof(unsigned));
}

void strideOf(Tensor *tensor, unsigned stride[MAX_TENSOR_DIMENSION]) {
  memcpy(stride, tensor->stride, MAX_TENSOR_DIMENSION * sizeof(unsigned));
}

void print(Tensor *tensor) {}

size_t LenofTensor(Tensor *tensor) {
  size_t result = 1;
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
    result *= tensor->shape[i];
  }
  return result;
}

size_t SizeofTensor(Tensor *tensor) {
  return LenofTensor(tensor) * sizeof(float);
}

void FreeTensor(Tensor *tensor) {
  free(tensor->data);
  free(tensor->grad);
}

void EmptyLike(Tensor *dst, Tensor *src) {
  memcpy(dst->shape, src->shape, sizeof(unsigned) * MAX_TENSOR_DIMENSION);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * MAX_TENSOR_DIMENSION);

  dst->data = (float *)malloc(SizeofTensor(dst));
  dst->grad = (float *)malloc(SizeofTensor(dst));
  memset(dst->grad, 0, SizeofTensor(dst));
}

void RefTensor(Tensor *dst, Tensor *src) {
  dst->data = src->data;
  dst->grad = src->grad;
  memcpy(dst->shape, src->shape, MAX_TENSOR_DIMENSION * sizeof(unsigned));
  memcpy(dst->stride, src->stride, MAX_TENSOR_DIMENSION * sizeof(unsigned));
}

void CreateEmptyTensor(Tensor *dst, size_t dim, size_t *shape) {
  memcpy(dst->shape + MAX_TENSOR_DIMENSION - dim, shape,
         sizeof(size_t) * MAX_TENSOR_DIMENSION);

  for (size_t i = 0; i < MAX_TENSOR_DIMENSION - dim; ++i) {
    dst->shape[i] = 1;
  }

  size_t stride = 1;
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
    dst->stride[MAX_TENSOR_DIMENSION - i - 1] = stride;
    stride *= dst->shape[MAX_TENSOR_DIMENSION - i - 1];
  }

  dst->data = (float *)malloc(SizeofTensor(dst));
  dst->grad = (float *)malloc(SizeofTensor(dst));
  memset(dst->grad, 0, SizeofTensor(dst));
}

void CreateTensor(Tensor *dst, size_t dim, size_t *shape, float *data) {
  CreateEmptyTensor(dst, dim, shape);
  memcpy(dst->data, data, SizeofTensor(dst));
}

void CreateOnes(Tensor *dst, size_t dim, size_t *shape) {
  CreateEmptyTensor(dst, dim, shape);
  const size_t length = LenofTensor(dst);
  for (size_t i = 0; i < length; ++i) {
    dst->data[i] = 1;
  }
}

void CreateZeros(Tensor *dst, size_t dim, size_t *shape) {
  CreateEmptyTensor(dst, dim, shape);
  memset(dst->data, 0, SizeofTensor(dst));
}

float Item(Tensor *tensor) { return *tensor->data; }

void ZeroGrad(Tensor *tensor) { memset(tensor->grad, 0, SizeofTensor(tensor)); }

void FillGrad(Tensor *tensor, float value) {
  const size_t length = LenofTensor(tensor);
  for (size_t i = 0; i < length; ++i) {
    tensor->data[i] = value;
  }
}

void GradUpdate(Tensor *dst, float grad_step) {
  const size_t length = LenofTensor(dst);
  for (size_t i = 0; i < length; ++i) {
    dst->data[i] -= grad_step * dst->grad[i];
  }
}
