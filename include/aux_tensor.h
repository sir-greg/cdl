#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <tensor.h>

#define __INIT_VIEW_OF_TENSOR(feature, view, x)                                \
  do {                                                                         \
    (view)->data = (x)->feature;                                               \
    memcpy((view)->shape, (x)->shape, sizeof(size_t) * MAX_TENSOR_DIMENSION);  \
    memcpy((view)->stride, (x)->stride,                                        \
           sizeof(size_t) * MAX_TENSOR_DIMENSION);                             \
  } while (0);

#define __INIT_VIEW_OF_TENSOR_T(feature, view, x, i, j)                        \
  do {                                                                         \
    (view)->data = (x)->feature;                                               \
    memcpy((view)->shape, (x)->shape, sizeof(size_t) * MAX_TENSOR_DIMENSION);  \
    memcpy((view)->stride, (x)->stride,                                        \
           sizeof(size_t) * MAX_TENSOR_DIMENSION);                             \
                                                                               \
    size_t tmp;                                                                \
    tmp = (view)->shape[i];                                                    \
    (view)->shape[i] = (view)->shape[j];                                       \
    (view)->shape[j] = tmp;                                                    \
                                                                               \
    tmp = (view)->stride[i];                                                   \
    (view)->stride[i] = (view)->stride[j];                                     \
    (view)->stride[j] = tmp;                                                   \
  } while (0);

#define __INIT_SLICE_OF_TENSOR(feature, view, x, shape, start)                 \
  do {                                                                         \
    (view)->data = (x)->feature;                                               \
    for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {                        \
      (view)->data += start[i] * (x)->shape[i];                                \
    }                                                                          \
    memcpy((view)->shape, shape, sizeof(size_t) * MAX_TENSOR_DIMENSION);       \
    memcpy((view)->stride, (x)->stride,                                        \
           sizeof(size_t) * MAX_TENSOR_DIMENSION);                             \
  } while (0);

#define INIT_VIEW_OF_TENSOR(view, x) __INIT_VIEW_OF_TENSOR(data, view, x)
#define INIT_GRAD_VIEW_OF_TENSOR(view, x) __INIT_VIEW_OF_TENSOR(grad, view, x)

#define INIT_VIEW_OF_TENSOR_T(view, x, i, j)                                   \
  __INIT_VIEW_OF_TENSOR_T(data, view, x, i, j)
#define INIT_GRAD_VIEW_OF_TENSOR_T(view, x, i, j)                              \
  __INIT_VIEW_OF_TENSOR_T(grad, view, x, i, j)

#define INIT_SLICE_OF_TENSOR(view, x, shape, start)                            \
  __INIT_SLICE_OF_TENSOR(data, view, x, shape, start)
#define INIT_GRAD_SLICE_OF_TENSOR(view, x, shape, start)                       \
  __INIT_SLICE_OF_TENSOR(grad, view, x, shape, start)

#define BATCH2_ELEMENT_PTR(view, batch1, batch2, i, j)                         \
  ((view)->data + batch1 * (view)->stride[MAX_TENSOR_DIMENSION - 4] +          \
   batch2 * (view)->stride[MAX_TENSOR_DIMENSION - 3] +                         \
   i * (view)->stride[MAX_TENSOR_DIMENSION - 2] +                              \
   j * (view)->stride[MAX_TENSOR_DIMENSION - 1])

#define BATCH_ELEMENT_PTR(view, batch, i, j)                                   \
  BATCH2_ELEMENT_PTR(view, 0, batch, i, j)

#define MATRIX_ELEMENT_PTR(view, i, j) BATCH_ELEMENT_PTR(view, 0, i, j)

#define INIT_BATCH_ITER(elem, view)                                            \
  do {                                                                         \
    (elem)->data = (view)->data;                                               \
                                                                               \
    memcpy((elem)->shape + 1, (view)->shape + 1, 2 * sizeof(size_t));          \
    (elem)->shape[0] = 1;                                                      \
                                                                               \
    memcpy((elem)->stride + 1, (view)->stride + 1, 2 * sizeof(size_t));        \
    (elem)->stride[0] = (elem)->shape[0] * (elem)->shape[1];                   \
  } while (0);

#define MOVE_BATCH_ITER(elem, view)                                            \
  do {                                                                         \
    (elem)->data += i * (view)->stride[MAX_TENSOR_DIMENSION - 3];              \
  } while (0);

#define INIT_BATCH_ELEMENT(elem, view, i)                                      \
  do {                                                                         \
    (elem)->data =                                                             \
        (view)->data + i * (view)->stride[MAX_TENSOR_DIMENSION - 3];           \
                                                                               \
    memcpy((elem)->shape + 1, (view)->shape + 1, 2 * sizeof(size_t));          \
    (elem)->shape[0] = 1;                                                      \
                                                                               \
    memcpy((elem)->stride + 1, (view)->stride + 1, 2 * sizeof(size_t));        \
    (elem)->stride[0] = (elem)->shape[0] * (elem)->shape[1];                   \
  } while (0);

#define __REF_AUX_TENSOR(feature, dst, src)                                    \
  do {                                                                         \
    (dst)->data = (src)->feature;                                              \
    (dst)->shape = (src)->shape;                                               \
    (dst)->stride = (src)->stride;                                             \
  } while (0);

#define REF_AUX_TENSOR(dst, src) __REF_AUX_TENSOR(data, dst, src)
#define REF_GRAD_AUX_TENSOR(dst, src) __REF_AUX_TENSOR(grad, dst, src)

#define __REF_SLICE_OF_TENSOR(feature, dst, src, slice_shape, slice_start)     \
  do {                                                                         \
    (dst)->data = (src)->feature;                                              \
    for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {                        \
      (dst)->data += slice_start[i] * (src)->stride[i];                        \
    }                                                                          \
    (dst)->shape = slice_shape;                                                \
    (dst)->stride = (src)->stride;                                             \
  } while (0);

#define REF_SLICE_TENSOR(dst, src, shape, start)                               \
  __REF_SLICE_OF_TENSOR(data, dst, src, shape, start)
#define REF_SLICE_GRAD_TENSOR(dst, src, shape, start)                          \
  __REF_SLICE_OF_TENSOR(grad, dst, src, shape, start)

#define RESET_AUX_TENSOR(dst, src)                                             \
  do {                                                                         \
    memcpy((dst)->shape, (src)->shape, sizeof(size_t) * MAX_TENSOR_DIMENSION); \
  } while (0);

#define MOVE_ALONG(iter, axis)                                                 \
  do {                                                                         \
    (iter)->data += (iter)->stride[axis];                                      \
  } while (0);

#define LEN_OF_TENSOR()

typedef struct AuxTensor {
  float *data;
  size_t shape[MAX_TENSOR_DIMENSION];
  size_t stride[MAX_TENSOR_DIMENSION];
} AuxTensor;

typedef struct RefAuxTensor {
  float *data;
  size_t *shape;
  size_t *stride;
} RefAuxTensor;

size_t SizeofAuxTensor(const AuxTensor *tensor);
size_t LenofAuxTensor(const AuxTensor *tensor);

size_t SizeofRefAuxTensor(const RefAuxTensor *tensor);
size_t LenofRefAuxTensor(const RefAuxTensor *tensor);

void FillZeros(AuxTensor *tensor);
void FillWith(AuxTensor *tensor, float value);

void RefFillZeros(RefAuxTensor *tensor);
void RefFillWith(RefAuxTensor *tensor, float value);
