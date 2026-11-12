#pragma once

#include "aux_tensor.h"
#include "tensor_basic.h"

#define VIEW_OF_TENSOR(x)                                                      \
  &(AuxTensor){.data = (x)->data,                                              \
               .shape = (unsigned[]){(x)->shape[0], (x)->shape[1]},            \
               .stride = (unsigned[]){(x)->stride[0], (x)->stride[1]}}

#define VIEW_OF_TENSOR_T(x)                                                    \
  &(AuxTensor){.data = (x)->data,                                              \
               .shape = (unsigned[]){(x)->shape[1], (x)->shape[0]},            \
               .stride = (unsigned[]){(x)->stride[1], (x)->stride[0]}}

#define SLICE_OF_TENSOR(x, shape, start)                                       \
  &(AuxTensor){.data = (x)->data + start[0] * (x)->stride[0] +                 \
                       start[1] * (x)->stride[1],                              \
               .shape = (unsigned[]){shape[0], shape[1]},                      \
               .stride = (unsigned[]){(x)->stride[0], (x)->stride[1]}}

#define GRAD_SLICE_OF_TENSOR(x, shape, start)                                  \
  &(AuxTensor){.data = (x)->grad + start[0] * (x)->stride[0] +                 \
                       start[1] * (x)->stride[1],                              \
               .shape = (unsigned[]){shape[0], shape[1]},                      \
               .stride = (unsigned[]){(x)->stride[0], (x)->stride[1]}}

#define GRAD_VIEW_OF_TENSOR(x)                                                 \
  &(AuxTensor){.data = (x)->grad,                                              \
               .shape = (unsigned[]){(x)->shape[0], (x)->shape[1]},            \
               .stride = (unsigned[]){(x)->stride[0], (x)->stride[1]}}

#define GRAD_VIEW_OF_TENSOR_T(x)                                               \
  &(AuxTensor){.data = (x)->grad,                                              \
               .shape = (unsigned[]){(x)->shape[1], (x)->shape[0]},            \
               .stride = (unsigned[]){(x)->stride[1], (x)->stride[0]}}

#define CONST_TENSOR(height, width, x)                                         \
  (&(AuxTensor){.data = x,                                                     \
                .shape = (unsigned[]){height, width},                          \
                .stride = (unsigned[]){width, 1}})

#define CONST_ROW(width, data) CONST_TENSOR(1, width, data)
#define CONST_COL(height, data) CONST_TENSOR(height, 1, data)
#define CONST_SCALAR(value) CONST_TENSOR(1, 1, (float[]){value})

void Tanh(Tensor *dst, Tensor *input);
void Sum(Tensor *dst, Tensor *input, int axis);
void Mean(Tensor *dst, Tensor *input, int axis);
void Affine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b);
void ReLU(Tensor *dst, Tensor *x);
void Softmax(Tensor *dst, Tensor *input, int axis);
void AllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                   Tensor *src);

void InitFromTanh(Tensor *dst, Tensor *input);
void InitFromSum(Tensor *dst, Tensor *input, int axis);
void InitFromMean(Tensor *dst, Tensor *input, int axis);
void InitFromAffine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b);
void InitFromReLU(Tensor *dst, Tensor *x);
void InitFromSoftmax(Tensor *dst, Tensor *input, int axis);
void InitFromAllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                           Tensor *src);

void TanhBackward(Tensor *tensor);
void SumBackward(Tensor *tensor);
void MeanBackward(Tensor *tensor);
void AffineBackward(Tensor *tensor);
void ReLUBackward(Tensor *tensor);
void SoftmaxBackward(Tensor *tensor);
void AllocateSliceBackward(Tensor *tensor);
