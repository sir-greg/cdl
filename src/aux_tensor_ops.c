#include <aux_tensor.h>
#include <aux_tensor_helpers.h>
#include <aux_tensor_ops.h>
#include <helpers.h>
#include <math.h>
#include <string.h>
#include <tensor.h>

#define BROADCAST_WALK_BINARY_SIMPLE(NAME, ASSIGN, OP)                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *first,                      \
            const RefAuxTensor *second) {                                      \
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
    const size_t length = LenofRefAuxTensor(&dst_iter);                        \
                                                                               \
    for (size_t i = 0; i < length; ++i) {                                      \
      *dst_iter.data ASSIGN *first_iter.data OP *second_iter.data;             \
                                                                               \
      if (i + 1 != length) {                                                   \
        BroadcastWalkBinary(0, index, &dst_iter, &first_iter, &second_iter);   \
      }                                                                        \
    }                                                                          \
  }

#define BROADCAST_WALK_BINARY_GENERAL(NAME, LVL, FUNC)                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *first,                      \
            const RefAuxTensor *second) {                                      \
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
    size_t length = ArrayProduct(dst_iter.shape, MAX_TENSOR_DIMENSION - LVL);  \
                                                                               \
    for (size_t i = 0; i < length; ++i) {                                      \
                                                                               \
      FUNC(&dst_iter, &first_iter, &second_iter);                              \
                                                                               \
      if (i + 1 != length) {                                                   \
        BroadcastWalkBinary(LVL, index, &dst_iter, &first_iter, &second_iter); \
      }                                                                        \
    }                                                                          \
  }

#define BROADCAST_WALK_SINGULAR_SIMPLE(NAME, ASSIGN)                           \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                    \
    RefAuxTensor dst_iter;                                                     \
    RefAuxTensor other_iter;                                                   \
                                                                               \
    REF_AUX_TENSOR(&dst_iter, dst);                                            \
    REF_AUX_TENSOR(&other_iter, other);                                        \
                                                                               \
    size_t index[MAX_TENSOR_DIMENSION];                                        \
    memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);                   \
                                                                               \
    const size_t length = LenofRefAuxTensor(&dst_iter);                        \
                                                                               \
    for (size_t i = 0; i < length; ++i) {                                      \
      *dst_iter.data ASSIGN *other_iter.data;                                  \
                                                                               \
      if (i + 1 != length) {                                                   \
        BroadcastWalkRegular(0, index, &dst_iter, &other_iter);                \
      }                                                                        \
    }                                                                          \
  }

#define SAME_SHAPE_OPERATION(NAME, ASSIGN)                                     \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                    \
    const size_t length = LenofRefAuxTensor(dst);                              \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN other->data[i];                                      \
    }                                                                          \
  }

#define SAME_SHAPE_FUNCTION(NAME, ASSIGN, FUNC)                                \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                    \
    const size_t length = LenofRefAuxTensor(dst);                              \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN FUNC(other->data[i]);                                \
    }                                                                          \
  }

#define SCALAR_OPERATION(NAME, ASSIGN)                                         \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *other) {                    \
    const size_t length = LenofRefAuxTensor(dst);                              \
    for (size_t i = 0; i < length; ++i) {                                      \
      dst->data[i] ASSIGN other->data[0];                                      \
    }                                                                          \
  }

#define AXIS_OPERATION(NAME, FUNC)                                             \
  void NAME(RefAuxTensor *dst, const RefAuxTensor *src, int axis) {            \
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
    const size_t length = LenofRefAuxTensor(dst) / dst->shape[axis];           \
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
        AxisWalkRegular(                                                       \
            index, (RefAuxTensor *[3]){&dst_iter, &src_iter, NULL}, axis);     \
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

BROADCAST_WALK_SINGULAR_SIMPLE(AssignBroadcast, =)
BROADCAST_WALK_SINGULAR_SIMPLE(AddBroadcast, +=)
BROADCAST_WALK_SINGULAR_SIMPLE(SubBroadcast, -=)
BROADCAST_WALK_SINGULAR_SIMPLE(MulBroadcast, *=)
BROADCAST_WALK_SINGULAR_SIMPLE(DivBroadcast, /=)

BROADCAST_WALK_BINARY_SIMPLE(SumBroadcastAssign, =, +)
BROADCAST_WALK_BINARY_SIMPLE(SubBroadcastAssign, =, -)
BROADCAST_WALK_BINARY_SIMPLE(MulBroadcastAssign, =, *)
BROADCAST_WALK_BINARY_SIMPLE(DivBroadcastAssign, =, /)

BROADCAST_WALK_BINARY_SIMPLE(SumBroadcastAdd, +=, +)
BROADCAST_WALK_BINARY_SIMPLE(SubBroadcastAdd, +=, -)
BROADCAST_WALK_BINARY_SIMPLE(MulBroadcastAdd, +=, *)
BROADCAST_WALK_BINARY_SIMPLE(DivBroadcastAdd, +=, /)

void MSESameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *input,
                        const RefAuxTensor *target) {
  const size_t length = LenofRefAuxTensor(input);
  dst->data[0] = 0;
  for (int i = 0; i < length; ++i) {
    float value = (input->data[i] - target->data[i]);
    dst->data[0] += value * value;
  }
  dst->data[0] /= length;
}

void CESameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *input,
                       const RefAuxTensor *target) {
  const size_t length = LenofRefAuxTensor(input);
  dst->data[0] = 0;
  for (int i = 0; i < length; ++i) {
    dst->data[0] += -target->data[i] * logf(input->data[i]);
  }
  dst->data[0] /= length;
}

void PowerSameShapeAdd(RefAuxTensor *dst, const RefAuxTensor *power,
                       const RefAuxTensor *input) {
  const size_t length = LenofRefAuxTensor(dst);
  for (int i = 0; i < length; ++i) {
    dst->data[i] += powf(input->data[i], power->data[0]);
  }
}

void PowerSameShapeAssign(RefAuxTensor *dst, const RefAuxTensor *power,
                          const RefAuxTensor *input) {
  const size_t length = LenofRefAuxTensor(dst);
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

// Broadcasted matrix mul (add to dst)
BROADCAST_WALK_BINARY_GENERAL(MultiplyBroadcastAdd, 2, MultiplySimpleAdd)

// Broadcasted matrix mul (assign to dst)
BROADCAST_WALK_BINARY_GENERAL(MultiplyBroadcastAssign, 2, MultiplySimpleAssign)

static inline float _ReLU(float x) { return (x > 0) ? x : 0; }

SAME_SHAPE_FUNCTION(ReLUAdd, +=, _ReLU)
SAME_SHAPE_FUNCTION(ReLUAssign, =, _ReLU)

SAME_SHAPE_FUNCTION(TanhAdd, +=, tanh)
SAME_SHAPE_FUNCTION(TanhAssign, =, tanh)

void AffineSimpleAdd(RefAuxTensor *dst, const RefAuxTensor *src,
                     const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplySimpleAdd(dst, W, src);
  if (b != NULL) {
    AddSameShape(dst, b);
  }
}

void AffineSimpleAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                        const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplySimpleAssign(dst, W, src);
  if (b != NULL) {
    AddSameShape(dst, b);
  }
}

void AffineBroadcastAdd(RefAuxTensor *dst, const RefAuxTensor *src,
                        const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplyBroadcastAdd(dst, W, src);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

void AffineBroadcastAssign(RefAuxTensor *dst, const RefAuxTensor *src,
                           const RefAuxTensor *W, const RefAuxTensor *b) {
  MultiplyBroadcastAssign(dst, W, src);
  if (b != NULL) {
    AddBroadcast(dst, b);
  }
}

static inline void _max_axis_op(RefAuxTensor *dst_iter, RefAuxTensor *src_iter,
                                RefAuxTensor *dst_subiter,
                                RefAuxTensor *src_subiter, int axis) {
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
                                RefAuxTensor *dst_subiter,
                                RefAuxTensor *src_subiter, int axis) {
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
                                RefAuxTensor *dst_subiter,
                                RefAuxTensor *src_subiter, int axis) {
  REF_AUX_TENSOR(src_subiter, src_iter);

  *dst_iter->data = 0;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_iter->data += *src_subiter->data;
    MOVE_ALONG(src_subiter, axis);
  }
}

static inline void _softmax_axis_op(RefAuxTensor *dst_iter,
                                    RefAuxTensor *src_iter,
                                    RefAuxTensor *dst_subiter,
                                    RefAuxTensor *src_subiter, int axis) {
  float mx = *src_subiter->data;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    mx = (mx > *src_subiter->data) ? mx : *src_subiter->data;
    MOVE_ALONG(src_subiter, axis);
  }

  src_subiter->data = src_iter->data;

  float sm = 0;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_subiter->data = expf(*src_subiter->data - mx);
    sm += *dst_subiter->data;
    MOVE_ALONG(src_subiter, axis);
    MOVE_ALONG(dst_subiter, axis);
  }

  dst_subiter->data = dst_iter->data;

  for (size_t j = 0; j < src_iter->shape[axis]; ++j) {
    *dst_subiter->data /= sm;
    MOVE_ALONG(dst_subiter, axis);
  }
}

AXIS_OPERATION(MaxAxis, _max_axis_op)
AXIS_OPERATION(MinAxis, _min_axis_op)
AXIS_OPERATION(SumAxis, _sum_axis_op)
AXIS_OPERATION(SoftmaxAxis, _softmax_axis_op)
