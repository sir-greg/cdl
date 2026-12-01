#pragma once
#include <tensor.h>
#include <aux_tensor.h>
#include <stddef.h>

void AssignSameShape(RefAuxTensor *dst, const RefAuxTensor *other);
void AddSameShape(RefAuxTensor *dst, const RefAuxTensor *other);
void SubSameShape(RefAuxTensor *dst, const RefAuxTensor *other);
void MulSameShape(RefAuxTensor *dst, const RefAuxTensor *other);
void DivSameShape(RefAuxTensor *dst, const RefAuxTensor *other);
void PowerSameShapeAdd(RefAuxTensor *dst, const RefAuxTensor *power,
                       const RefAuxTensor *other);
void PowerSameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *power,
                          const RefAuxTensor *other);

void MSESameShapeAssign(RefAuxTensor* dst, const RefAuxTensor* input, const RefAuxTensor* target);

void AssignScalar(RefAuxTensor *dst, const RefAuxTensor *other);
void AddScalar(RefAuxTensor *dst, const RefAuxTensor *other);
void SubScalar(RefAuxTensor *dst, const RefAuxTensor *other);
void MulScalar(RefAuxTensor *dst, const RefAuxTensor *other);
void DivScalar(RefAuxTensor *dst, const RefAuxTensor *other);

void SumBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *first,
                        const RefAuxTensor *second);
void SubBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *first,
                        const RefAuxTensor *second);
void MulBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *first,
                        const RefAuxTensor *second);
void DivBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *first,
                        const RefAuxTensor *second);

void SumBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *first,
                     const RefAuxTensor *second);
void SubBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *first,
                     const RefAuxTensor *second);
void MulBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *first,
                     const RefAuxTensor *second);
void DivBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *first,
                     const RefAuxTensor *second);

void AssignBroadcast(RefAuxTensor *dst, const RefAuxTensor *other);
void AddBroadcast(RefAuxTensor *dst, const RefAuxTensor *other);
void SubBroadcast(RefAuxTensor *dst, const RefAuxTensor *other);
void MulBroadcast(RefAuxTensor *dst, const RefAuxTensor *other);
void DivBroadcast(RefAuxTensor *dst, const RefAuxTensor *other);

void MultiplySimpleAdd(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                       const RefAuxTensor *secondAuxTensor);
void MultiplySimpleAssign(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                          const RefAuxTensor *secondAuxTensor);

void MultiplyBatchedAdd(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                        const RefAuxTensor *secondAuxTensor);
void MultiplyBatchedAssign(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                           const RefAuxTensor *secondAuxTensor);

void MultiplyBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                          const RefAuxTensor *secondAuxTensor);
void MultiplyBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                             const RefAuxTensor *secondAuxTensor);

void FetchBroadcastShapeResult(size_t shape[MAX_TENSOR_DIMENSION],
                               size_t dont_touch_last, const RefAuxTensor *first,
                               const RefAuxTensor *second);
void FetchMultiplicationBroadcastShapeResult(size_t shape[MAX_TENSOR_DIMENSION],
                                             const RefAuxTensor *first,
                                             const RefAuxTensor *second);

void AffineSimpleAdd(RefAuxTensor *dst, const RefAuxTensor *src, const RefAuxTensor *W,
                     const RefAuxTensor *b);
void AffineSimpleAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                        const RefAuxTensor *W, const RefAuxTensor *b);
void AffineBatchedAdd(RefAuxTensor *dst, const RefAuxTensor *src, const RefAuxTensor *W,
                      const RefAuxTensor *b);
void AffineBatchedAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                         const RefAuxTensor *W, const RefAuxTensor *b);
void AffineBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *src, const RefAuxTensor *W,
                      const RefAuxTensor *b);
void AffineBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                         const RefAuxTensor *W, const RefAuxTensor *b);

void TanhAdd(RefAuxTensor *dst, const RefAuxTensor *src);
void TanhAssign(RefAuxTensor *dst, const RefAuxTensor *src);

void ReLUAdd(RefAuxTensor *dst, const RefAuxTensor *src);
void ReLUAssign(RefAuxTensor *dst, const RefAuxTensor *src);

void SoftmaxAxis(RefAuxTensor *dst, const RefAuxTensor *src, int axis);
void SumAxis(RefAuxTensor* dst, const RefAuxTensor* src, int axis);
void MaxAxis(RefAuxTensor* dst, const RefAuxTensor* src, int axis);
void MinAxis(RefAuxTensor* dst, const RefAuxTensor* src, int axis);

void AssignTensor(RefAuxTensor *dst, const RefAuxTensor *src);
