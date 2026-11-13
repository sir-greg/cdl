#include "tensor_basic.h"
#include <aux_tensor.h>
#include <debug_utils.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void shapeOf(Tensor *tensor, unsigned shape[2]) {
  memcpy(shape, tensor->shape, 2 * sizeof(unsigned));
}

void strideOf(Tensor *tensor, unsigned stride[2]) {
  memcpy(stride, tensor->stride, 2 * sizeof(unsigned));
}

void print(Tensor *tensor) {
  fprintf(stdout, "value:\n");
  _print(VIEW_OF_TENSOR(tensor));
  fprintf(stdout, "grad:\n");
  _print(GRAD_VIEW_OF_TENSOR(tensor));
}

unsigned LenofTensor(Tensor *tensor) {
  return tensor->shape[0] * tensor->shape[1];
}

unsigned SizeofTensor(Tensor *tensor) {
  return tensor->shape[0] * tensor->shape[1] * sizeof(float);
}

void FreeTensor(Tensor *tensor) {
  free(tensor->data);
  free(tensor->grad);
  if (tensor->backward_args) {
    free(tensor->backward_args);
    tensor->backward_args = NULL;
  }
}

void EmptyLike(Tensor *dst, Tensor *src) {
  memcpy(dst->shape, src->shape, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);

  dst->data = (float *)malloc(SizeofTensor(dst));
  dst->grad = (float *)malloc(SizeofTensor(dst));
  memset(dst->grad, 0, SizeofTensor(dst));

  dst->backward = NULL;
  dst->backward_args = NULL;

  dst->no_grad = src->no_grad;
}

void ChangeView(Tensor *tensor, unsigned shape[2]) {
  if (shape[0] == -1) {
    shape[0] = LenofTensor(tensor) / shape[1];
  } else if (shape[1] == -1) {
    shape[1] = LenofTensor(tensor) / shape[0];
  }
  memcpy(tensor->shape, shape, sizeof(unsigned) * 2);

  tensor->stride[0] = shape[1];
  tensor->stride[1] = 1;
}

void ChangeViewAndStride(Tensor *tensor, unsigned shape[2],
                         unsigned stride[2]) {
  if (shape[0] == -1) {
    shape[0] = LenofTensor(tensor) / shape[1];
  } else if (shape[1] == -1) {
    shape[1] = LenofTensor(tensor) / shape[0];
  }
  memcpy(tensor->shape, shape, sizeof(unsigned) * 2);
  memcpy(tensor->stride, stride, sizeof(unsigned) * 2);
}

void RefTensor(Tensor *dst, Tensor *src) {
  dst->data = src->data;
  dst->grad = src->grad;
  memcpy(dst->shape, src->shape, 2 * sizeof(unsigned));
  memcpy(dst->stride, src->stride, 2 * sizeof(unsigned));

  dst->backward = src->backward;
  dst->backward_args = src->backward_args;
  dst->no_grad = src->no_grad;
}

void InitFromChangeView(Tensor *dst, Tensor *tensor, unsigned shape[2]) {

  RefTensor(dst, tensor);
  ChangeView(dst, shape);
}

void InitFromChangeViewAndStride(Tensor *dst, Tensor *tensor, unsigned shape[2],
                                 unsigned stride[2]) {

  RefTensor(dst, tensor);
  ChangeViewAndStride(dst, shape, stride);
}

void CreateEmptyRow(int length, Tensor *dst) {
  CreateEmptyTensor((int[]){1, length}, dst);
}

void CreateEmptyColumn(int length, Tensor *dst) {
  CreateEmptyTensor((int[]){length, 1}, dst);
}

void CreateEmptyTensor(unsigned shape[2], Tensor *tensor) {
  memcpy(tensor->shape, shape, sizeof(unsigned) * 2);
  tensor->stride[0] = shape[1];
  tensor->stride[1] = 1;

  tensor->data = (float *)malloc(SizeofTensor(tensor));
  tensor->grad = (float *)malloc(SizeofTensor(tensor));
  memset(tensor->grad, 0, SizeofTensor(tensor));

  tensor->backward = NULL;
  tensor->backward_args = NULL;

  tensor->no_grad = true;
}

void CreateRow(int length, float *data, Tensor *dst) {
  CreateEmptyRow(length, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

void CreateColumn(int length, float *data, Tensor *dst) {
  CreateEmptyColumn(length, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

void CreateTensor(unsigned shape[2], float *data, Tensor *dst) {
  CreateEmptyTensor(shape, dst);
  memcpy(dst->data, data, shape[0] * shape[1] * sizeof(float));
}

void CreateOnes(unsigned int *shape, Tensor *dst) {
    CreateEmptyTensor(shape);
    for (int i = 0; i < )
}

float Item(Tensor *tensor) { return *tensor->data; }

void ZeroGrad(Tensor *tensor) { memset(tensor->grad, 0, SizeofTensor(tensor)); }

void FillGrad(Tensor *tensor, float value) {
  for (int i = 0; i < tensor->shape[0]; ++i) {
    for (int j = 0; j < tensor->shape[1]; ++j) {
      *elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j) = value;
    }
  }
}
