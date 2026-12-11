#include <tensor.h>
#pragma once
// 
// void Tanh(Tensor *dst, Tensor *input);
// void Sum(Tensor *dst, Tensor *input, int axis);
// void Mean(Tensor *dst, Tensor *input, int axis);
// void Affine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b);
// void ReLU(Tensor *dst, Tensor *x);
// void Softmax(Tensor *dst, Tensor *input, int axis);
// void AllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
//                    Tensor *src);
// 
// void InitFromTanh(Tensor *dst, Tensor *input);
// void InitFromSum(Tensor *dst, Tensor *input, int axis);
// void InitFromMean(Tensor *dst, Tensor *input, int axis);
// void InitFromAffine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b);
// void InitFromReLU(Tensor *dst, Tensor *x);
// void InitFromSoftmax(Tensor *dst, Tensor *input, int axis);
// void InitFromAllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
//                            Tensor *src);
// 
// void TanhBackward(Tensor *tensor);
// void SumBackward(Tensor *tensor);
// void MeanBackward(Tensor *tensor);
// void AffineBackward(Tensor *tensor);
// void ReLUBackward(Tensor *tensor);
// void SoftmaxBackward(Tensor *tensor);
// void AllocateSliceBackward(Tensor *tensor);
