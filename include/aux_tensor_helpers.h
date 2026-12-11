#pragma once
#include <aux_tensor.h>

void BroadcastWalkBinary(size_t dim, size_t *index, RefAuxTensor *dst_iter,
                            RefAuxTensor *first_iter,
                            RefAuxTensor *second_iter);

void BroadcastWalkRegular(size_t dim, size_t *index, RefAuxTensor *dst_iter,
                             RefAuxTensor *other_iter);

void AxisWalkRegular(size_t *index, RefAuxTensor **iters, size_t axis);
