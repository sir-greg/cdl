#include "aux_tensor.h"
#include "tensor.h"
#include <aux_tensor_ops.h>
#include <math.h>
#include <string.h>

// functions for moving to the next element of tensor/the next dim-dimensional
// element of the batch
static inline void _broadcast_walk_binary(size_t dim, size_t *index,
                                          RefAuxTensor *dst_iter,
                                          RefAuxTensor *first_iter,
                                          RefAuxTensor *second_iter) {
  int j = MAX_TENSOR_DIMENSION - 1 - dim;
  while (j >= 0 && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    if (first_iter->shape[j] != 1) {
      first_iter->data -= first_iter->stride[j] * index[j];
    }
    if (second_iter->shape[j] != 1) {
      second_iter->data -= second_iter->stride[j] * index[j];
    }
    index[j] = 0;
    --j;
  }
  ++index[j];
  dst_iter->data += dst_iter->stride[j];
  if (first_iter->shape[j] != 1) {
    first_iter->data += first_iter->stride[j];
  }
  if (second_iter->shape[j] != 1) {
    second_iter->data += second_iter->stride[j];
  }
}

static inline void _broadcast_walk_regular(size_t dim, size_t *index,
                                           RefAuxTensor *dst_iter,
                                           RefAuxTensor *other_iter) {
  int j = MAX_TENSOR_DIMENSION - 1 - dim;
  while (j >= 0 && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    if (other_iter->shape[j] != 1) {
      other_iter->data -= other_iter->stride[j] * index[j];
    }
    index[j] = 0;
    --j;
  }
  ++index[j];
  dst_iter->data += dst_iter->stride[j];
  if (other_iter->shape[j] != 1) {
    other_iter->data += other_iter->stride[j];
  }
}

static inline void _axis_walk_regular(size_t *index, RefAuxTensor *dst_iter,
                                      RefAuxTensor *other_iter, size_t axis) {
  int j = MAX_TENSOR_DIMENSION - 1;
  while (j > axis && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    other_iter->data -= other_iter->stride[j] * index[j];
    index[j] = 0;
    --j;
  }
  --j;
  while (j >= 0 && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    other_iter->data -= other_iter->stride[j] * index[j];
    index[j] = 0;
    --j;
  }
  ++index[j];
  dst_iter->data += dst_iter->stride[j];
  other_iter->data += other_iter->stride[j];
}

#define BROADCAST_WALK_BINARY_SIMPLE(NAME, ASSIGN, OP)                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *first, const RefAuxTensor *second) { \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor first_iter;                                                   \
    RefAuxTensor second_iter;                                                  \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&first_iter, first);                                        \
    REF_AUX_TENSOR(&second_iter, second);                                      \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION];                                        \
    memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);                   \
                                                                               \
    *dst_iter.data ASSIGN *first_iter.data OP *second_iter.data;               \
    const size_t length = LenofAuxTensor(&dst_iter);                           \
                                                                               \
    for (size_t i = 0; i + 1 < length; ++i) {                                  \
                                                                               \
      _broadcast_walk_binary(0, index, &dst_iter, &first_iter, &second_iter);  \
                                                                               \
      *dst_iter.data ASSIGN *first_iter.data OP *second_iter.data;             \
    }                                                                          \
  }

#define BROADCAST_WALK_BINARY_GENERAL(NAME, LVL, FUNC)                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *first, const RefAuxTensor *second) { \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor first_iter;                                                   \
    RefAuxTensor second_iter;                                                  \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&first_iter, first);                                        \
    REF_AUX_TENSOR(&second_iter, second);                                      \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION - LVL];                                  \
    memset(index, 0, sizeof(size_t) * (MAX_TENSOR_DIMENSION - LVL));           \
                                                                               \
    FUNC(&dst_iter, &first_iter, &second_iter);                                \
    const size_t length = LenofAuxTensor(&dst_iter);                           \
                                                                               \
    for (size_t i = 0; i + 1 < length; ++i) {                                  \
                                                                               \
      _broadcast_walk_binary(LVL, index, &dst_iter, &first_iter,               \
                             &second_iter);                                    \
                                                                               \
      FUNC(&dst_iter, &first_iter, &second_iter);                              \
    }                                                                          \
  }

#define BROADCAST_WALK_BINARY_GENERAL(NAME, LVL, FUNC)                         \
  void NAME(void* config) { \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor first_iter;                                                   \
    RefAuxTensor second_iter;                                                  \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&first_iter, first);                                        \
    REF_AUX_TENSOR(&second_iter, second);                                      \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION - LVL];                                  \
    memset(index, 0, sizeof(size_t) * (MAX_TENSOR_DIMENSION - LVL));           \
                                                                               \
    FUNC(&dst_iter, &first_iter, &second_iter);                                \
    const size_t length = LenofAuxTensor(&dst_iter);                           \
                                                                               \
    for (size_t i = 0; i + 1 < length; ++i) {                                  \
                                                                               \
      _broadcast_walk_binary(LVL, index, &dst_iter, &first_iter,               \
                             &second_iter);                                    \
                                                                               \
      FUNC(&dst_iter, &first_iter, &second_iter);                              \
    }                                                                          \
  }

#define BROADCAST_WALK_SINGULAR_SIMPLE(NAME, ASSIGN)                           \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                          \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor other_iter;                                                   \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&other_iter, other);                                        \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION];                                        \
    memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);                   \
                                                                               \
    *dst_iter.data ASSIGN *other_iter.data;                                    \
    const size_t length = LenofAuxTensor(&dst_iter);                           \
                                                                               \
    for (size_t i = 0; i + 1 < length; ++i) {                                  \
                                                                               \
      _broadcast_walk_regular(0, index, &dst_iter, &other_iter);               \
                                                                               \
      *dst_iter.data ASSIGN *other_iter.data;                                  \
    }                                                                          \
  }

#define SAME_SHAPE_OPERATION(NAME, ASSIGN)                                     \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                          \
    const size_t length = LenofAuxTensor(dst);                                 \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN other->data[i];                                      \
    }                                                                          \
  }

#define SAME_SHAPE_FUNCTION(NAME, ASSIGN, FUNC)                                \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                          \
    const size_t length = LenofAuxTensor(dst);                                 \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN FUNC(other->data[i]);                                \
    }                                                                          \
  }

#define SCALAR_OPERATION(NAME, ASSIGN)                                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                          \
    const size_t length = LenofAuxTensor(dst);                                 \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN other->data[0];                                      \
    }                                                                          \
  }

#define COLLAPSE_AXIS_OPERATION(NAME, FUNC)                                    \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *src, int axis) {                  \
    if (axis < 0) {                                                            \
      axis += MAX_TENSOR_DIMENSION;                                            \
    }                                                                          \
                                                                               \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor src_iter;                                                     \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&src_iter, src);                                            \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION];                                        \
    memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);                   \
                                                                               \
    const size_t length = LenofAuxTensor(dst);                                 \
                                                                               \
    RefAuxTensor dst_subiter;                                                  \
    RefAuxTensor src_subiter;                                                  \
    for (size_t i = 0; i < length; ++i) {                                      \
      REF_AUX_TENSOR(&src_subiter, &src_iter);                                 \
      REF_AUX_TENSOR(&dst_subiter, &dst_iter);                                 \
                                                                               \
      FUNC(&dst_iter, &src_iter, &dst_subiter, &src_subiter, axis);            \
                                                                               \
      if (i + 1 != length) {                                                   \
        _axis_walk_regular(index, &dst_iter, &src_iter, axis);                 \
      }                                                                        \
    }                                                                          \
  }

#define NOCOLLAPSE_AXIS_OPERATION(NAME, FUNC)                                  \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *src, int axis) {                  \
    if (axis < 0) {                                                            \
      axis += MAX_TENSOR_DIMENSION;                                            \
    }                                                                          \
                                                                               \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor src_iter;                                                     \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&src_iter, src);                                            \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION];                                        \
    memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);                   \
                                                                               \
    const size_t length = LenofAuxTensor(dst);                                 \
                                                                               \
    RefAuxTensor src_subiter;                                                  \
    RefAuxTensor dst_subiter;                                                  \
    for (size_t i = 0; i < length; ++i) {                                      \
      REF_AUX_TENSOR(&dst_subiter, &dst_iter);                                 \
      REF_AUX_TENSOR(&src_subiter, &src_iter);                                 \
                                                                               \
      FUNC(&dst_subiter, &src_subiter, &dst_subiter, &src_subiter, axis);      \
      if (i + 1 != length) {                                                   \
        _axis_walk_regular(index, &dst_iter, &src_iter, axis);                 \
      }                                                                        \
    }                                                                          \
  }

SAME_SHAPE_OPERATION(AssignSameShape, =)
SAME_SHAPE_OPERATION(AddSameShape, +=)
SAME_SHAPE_OPERATION(SubSameShape, -=)
SAME_SHAPE_OPERATION(MulSameShape, *=)
SAME_SHAPE_OPERATION(DivSameShape, /=)

SCALAR_OPERATION(AssignScalar, =)
SCALAR_OPERATION(AddScalar, +=)
SCALAR_OPERATION(SubScalar, -=)
SCALAR_OPERATION(MulScalar, *=)
SCALAR_OPERATION(DivScalar, /=)

BROADCAST_WALK_BINARY_SIMPLE(SumBroadcastAssign, =, +)
BROADCAST_WALK_BINARY_SIMPLE(SubBroadcastAssign, =, -)
BROADCAST_WALK_BINARY_SIMPLE(MulBroadcastAssign, =, *)
BROADCAST_WALK_BINARY_SIMPLE(DivBroadcastAssign, =, /)

BROADCAST_WALK_BINARY_SIMPLE(SumBroadcastAdd, +=, +)
BROADCAST_WALK_BINARY_SIMPLE(SubBroadcastAdd, +=, -)
BROADCAST_WALK_BINARY_SIMPLE(MulBroadcastAdd, +=, *)
BROADCAST_WALK_BINARY_SIMPLE(DivBroadcastAdd, +=, /)

BROADCAST_WALK_SINGULAR_SIMPLE(AssignBroadcast, =)
BROADCAST_WALK_SINGULAR_SIMPLE(AddBroadcast, +=)
BROADCAST_WALK_SINGULAR_SIMPLE(SubBroadcast, -=)
BROADCAST_WALK_SINGULAR_SIMPLE(MulBroadcast, *=)
BROADCAST_WALK_SINGULAR_SIMPLE(DivBroadcast, /=)

void MSESameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *input,
                        const RefAuxTensor *target) {
  const size_t length = LenofAuxTensor(dst);
  dst->data[0] = 0;
  for (int i = 0; i < length; ++i) {
    float value = (input->data[i] - target->data[i]);
    dst->data[0] += value * value;
  }
}

void PowerSameShapeAdd(RefAuxTensor *dst, const RefAuxTensor *power,
                       const RefAuxTensor *input) {
  const size_t length = LenofAuxTensor(dst);
  for (int i = 0; i < length; ++i) {
    dst->data[i] += powf(input->data[i], power->data[0]);
  }
}

void PowerSameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *power,
                          const RefAuxTensor *input) {
  const size_t length = LenofAuxTensor(dst);
  for (int i = 0; i < length; ++i) {
    dst->data[i] = powf(input->data[i], power->data[0]);
  }
}

// Simple matrix multiplication:
// firstAuxTensor and secondAuxTensor are not batched
// (which means, that dimensions from 0 to -3 included are
// equal to 1)
void MultiplySimpleAdd(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                       const RefAuxTensor *secondAuxTensor) {
  for (size_t i = 0; i < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 2]; ++i) {
    for (size_t j = 0; j < secondAuxTensor->shape[MAX_TENSOR_DIMENSION - 1];
         ++j) {
      for (size_t k = 0; k < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 1];
           ++k) {
        *MATRIX_ELEMENT_PTR(dst, i, j) +=
            *MATRIX_ELEMENT_PTR(firstAuxTensor, i, k) *
            *MATRIX_ELEMENT_PTR(secondAuxTensor, k, j);
      }
    }
  }
}

void MultiplySimpleAssign(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                          const RefAuxTensor *secondAuxTensor) {
  for (size_t i = 0; i < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 2]; ++i) {
    for (size_t j = 0; j < secondAuxTensor->shape[MAX_TENSOR_DIMENSION - 1];
         ++j) {
      *MATRIX_ELEMENT_PTR(dst, i, j) = 0;
      for (size_t k = 0; k < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 1];
           ++k) {
        *MATRIX_ELEMENT_PTR(dst, i, j) +=
            *MATRIX_ELEMENT_PTR(firstAuxTensor, i, k) *
            *MATRIX_ELEMENT_PTR(secondAuxTensor, k, j);
      }
    }
  }
}

// Batched matrix multiplication:
// dimensions from 0 to -4 of first- and secondAuxTensor are 1
// dimension -3 for both tensors is the same
// dimensions -2 and -1 are valid by matrix mul rules
void MultiplyBatchedAdd(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                        const RefAuxTensor *secondAuxTensor) {
  RefAuxTensor dst_iter;
  RefAuxTensor first_iter;
  RefAuxTensor second_iter;
  INIT_BATCH_ITER(&dst_iter, dst);
  INIT_BATCH_ITER(&first_iter, firstAuxTensor);
  INIT_BATCH_ITER(&second_iter, secondAuxTensor);
  for (size_t i = 0; i < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 3]; ++i) {
    MultiplySimpleAdd(&dst_iter, &first_iter, &second_iter);
    MOVE_BATCH_ITER(&dst_iter, dst);
    MOVE_BATCH_ITER(&first_iter, firstAuxTensor);
    MOVE_BATCH_ITER(&second_iter, secondAuxTensor);
  }
}

void MultiplyBatchedAssign(RefAuxTensor *dst, const RefAuxTensor *firstAuxTensor,
                           const RefAuxTensor *secondAuxTensor) {
  RefAuxTensor dst_iter;
  RefAuxTensor first_iter;
  RefAuxTensor second_iter;
  INIT_BATCH_ITER(&dst_iter, dst);
  INIT_BATCH_ITER(&first_iter, firstAuxTensor);
  INIT_BATCH_ITER(&second_iter, secondAuxTensor);
  for (size_t i = 0; i < firstAuxTensor->shape[MAX_TENSOR_DIMENSION - 3]; ++i) {
    MultiplySimpleAssign(&dst_iter, &first_iter, &second_iter);
    MOVE_BATCH_ITER(&dst_iter, dst);
    MOVE_BATCH_ITER(&first_iter, firstAuxTensor);
    MOVE_BATCH_ITER(&second_iter, secondAuxTensor);
  }
}

// Broadcasted matrix mul (add to dst)
BROADCAST_WALK_BINARY_GENERAL(MultiplyBroadcastAdd, 2, MultiplySimpleAdd)

// Broadcasted matrix mul (assign to dst)
BROADCAST_WALK_BINARY_GENERAL(MultiplyBroadcastAssign, 2, MultiplySimpleAssign)

void FetchBroadcastShapeResult(size_t *shape, size_t dont_touch_last,
                               const RefAuxTensor *first,
                               const RefAuxTensor *second) {
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION - dont_touch_last; ++i) {
    shape[i] = (first->shape[i] > second->shape[i]) ? first->shape[i]
                                                    : second->shape[i];
  }
}

void FetchMultiplicationBroadcastShapeResult(size_t *shape,
                                             const RefAuxTensor *first,
                                             const RefAuxTensor *second) {
  FetchBroadcastShapeResult(shape, 2, first, second);
  shape[MAX_TENSOR_DIMENSION - 2] = first->shape[MAX_TENSOR_DIMENSION - 2];
  shape[MAX_TENSOR_DIMENSION - 1] = second->shape[MAX_TENSOR_DIMENSION - 1];
}

static inline float _ReLU(float x) { return (x > 0) ? x : 0; }

SAME_SHAPE_FUNCTION(ReLUAdd, +=, _ReLU)
SAME_SHAPE_FUNCTION(ReLUAssign, =, _ReLU)

SAME_SHAPE_FUNCTION(TanhAdd, +=, tanh)
SAME_SHAPE_FUNCTION(TanhAssign, =, tanh)

void AffineSimpleAdd(RefAuxTensor *dst, const RefAuxTensor *src, const RefAuxTensor *W,
                     const RefAuxTensor *b) {
  MultiplySimpleAdd(dst, src, W);
  if (b != NULL) {
    AddSameShape(dst, b);
  }
}

void AffineSimpleAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                        const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplySimpleAssign(dst, src, W);
  if (b != NULL) {
    AddSameShape(dst, b);
  }
}

void AffineBatchedAdd(RefAuxTensor *dst, const RefAuxTensor *src, const RefAuxTensor *W,
                      const RefAuxTensor *b) {
  MultiplyBatchedAdd(dst, src, W);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

void AffineBatchedAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                         const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplyBatchedAssign(dst, src, W);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

void AffineBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *src,
                        const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplyBroadcastAdd(dst, src, W);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

void AffineBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                           const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplyBroadcastAssign(dst, src, W);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

static inline void _max_axis_op(RefAuxTensor *dst_iter, RefAuxTensor *src_iter,
                                RefAuxTensor *dst_subiter, RefAuxTensor *src_subiter,
                                int axis) {
  *dst_iter->data = *src_subiter->data;
  MOVE_ALONG(src_subiter, axis)

  for (size_t j = 0; j + 1 < src_subiter->shape[axis]; ++j) {
    *dst_iter->data = (*dst_iter->data < *src_subiter->data)
                          ? *src_subiter->data
                          : *dst_iter->data;
    MOVE_ALONG(src_subiter, axis);
  }
}

static inline void _min_axis_op(RefAuxTensor *dst_iter, RefAuxTensor *src_iter,
                                RefAuxTensor *dst_subiter, RefAuxTensor *src_subiter,
                                int axis) {
  *dst_iter->data = *src_subiter->data;
  MOVE_ALONG(src_subiter, axis)

  for (size_t j = 0; j + 1 < src_subiter->shape[axis]; ++j) {
    *dst_iter->data = (*dst_iter->data > *src_subiter->data)
                          ? *src_subiter->data
                          : *dst_iter->data;
    MOVE_ALONG(src_subiter, axis);
  }
}

static inline void _sum_axis_op(RefAuxTensor *dst_iter, RefAuxTensor *src_iter,
                                RefAuxTensor *dst_subiter, RefAuxTensor *src_subiter,
                                int axis) {
  REF_AUX_TENSOR(src_subiter, src_iter);

  *dst_iter->data = 0;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_iter->data += *src_subiter->data;
    MOVE_ALONG(src_subiter, axis);
  }
}

static inline void _softmax_axis_op(RefAuxTensor *dst_iter, RefAuxTensor *src_iter,
                                    RefAuxTensor *dst_subiter,
                                    RefAuxTensor *src_subiter, int axis) {
  float mx = *src_subiter->data;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    mx = (mx > *src_subiter->data) ? mx : *src_subiter->data;
    MOVE_ALONG(src_subiter, axis);
  }

  RESET_AUX_TENSOR(src_subiter, src_iter);
  float sm = 0;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_subiter->data = expf(*src_subiter->data - mx);
    sm += *dst_subiter->data;
    MOVE_ALONG(src_subiter, axis);
    MOVE_ALONG(dst_subiter, axis);
  }

  RESET_AUX_TENSOR(dst_subiter, dst_iter);

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_subiter->data /= sm;
    MOVE_ALONG(dst_subiter, axis);
  }
}

COLLAPSE_AXIS_OPERATION(MaxAxis, _max_axis_op)
COLLAPSE_AXIS_OPERATION(MinAxis, _min_axis_op)
COLLAPSE_AXIS_OPERATION(SumAxis, _sum_axis_op)
NOCOLLAPSE_AXIS_OPERATION(SoftmaxAxis, _softmax_axis_op)
