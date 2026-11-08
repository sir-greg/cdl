#pragma once

#include "tensor_basic.h"

#define VIEW_OF_TENSOR(x)                                                      \
  &(AuxTensor){.data = x->data, .shape = x->shape, .stride = x->stride}

#define VIEW_OF_TENSOR_T(x)                                                    \
  &(AuxTensor){.data = x->data,                                                \
               .shape = x->shape,                                              \
               .stride = (unsigned[]){x->stride[1], x->stride[0]}}

#define GRAD_VIEW_OF_TENSOR(x)                                                 \
  &(AuxTensor){.data = x->grad, .shape = x->shape, .stride = x->stride}

#define GRAD_VIEW_OF_TENSOR_T(x)                                               \
  &(AuxTensor){.data = x->grad,                                                \
               .shape = x->shape,                                              \
               .stride = (unsigned[]){x->stride[1], x->stride[0]}}

void Tanh(Tensor *dst, Tensor *input);
void Sum(Tensor *dst, Tensor *input, int axis);
void Mean(Tensor *dst, Tensor *input, int axis);
void Affine(Tensor* dst, Tensor* W, Tensor* x, Tensor* b);
void ReLU(Tensor* dst, Tensor* x);
void Softmax(Tensor *dst, Tensor *input, int axis);

void InitFromTanh(Tensor *dst, Tensor *input);
void InitFromSum(Tensor *dst, Tensor *input, int axis);
void InitFromMean(Tensor *dst, Tensor *input, int axis);
void InitFromAffine(Tensor* dst, Tensor* W, Tensor* x, Tensor* b);
void InitFromReLU(Tensor* dst, Tensor* x);
void InitFromSoftmax(Tensor *dst, Tensor *input, int axis);

void TanhBackward(Tensor *tensor);
void SumBackward(Tensor *tensor);
void MeanBackward(Tensor *tensor);
void AffineBackward(Tensor* tensor);
void ReLUBackward(Tensor* tensor);
void SoftmaxBackward(Tensor *tensor);
