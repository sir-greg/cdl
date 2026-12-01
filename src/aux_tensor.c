#include <aux_tensor.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void Zerofy(AuxTensor *tensor) {
  memset(tensor->data, 0, SizeofAuxTensor(tensor));
}

static inline size_t _calc_total_size(size_t *shape) {
  size_t result = 1;
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
    result *= shape[i];
  }
  return result;
}

size_t SizeofAuxTensor(AuxTensor *tensor) {
  return _calc_total_size(tensor->shape) * sizeof(float);
}

size_t LenofAuxTensor(AuxTensor *tensor) {
  return _calc_total_size(tensor->shape);
}

size_t SizeofRefAuxTensor(RefAuxTensor *tensor) {
  return _calc_total_size(tensor->shape) * sizeof(float);
}

size_t LenofRefAuxTensor(RefAuxTensor *tensor) {
  return _calc_total_size(tensor->shape);
}

void CreateEmptyAuxTensor(AuxTensor *dst, size_t *shape) {
  memcpy(dst->shape, shape, MAX_TENSOR_DIMENSION * sizeof(size_t));
  size_t current = 1;
  for (int i = MAX_TENSOR_DIMENSION - 1; i > -1; --i) {
    dst->stride[i] = current;
    current *= dst->shape[i];
  }
  current *= dst->shape[0];
  dst->data = malloc(current);
}

void DestroyAuxTensor(AuxTensor *dst) { free(dst->data); }

void _print(AuxTensor *tensor) {
  //  fprintf(stdout, "[\n");
  //  for (size_t i = 0; i < tensor->shape[0]; ++i) {
  //    fprintf(stdout, "[");
  //    for (size_t j = 0; j < tensor->shape[1]; ++j) {
  //      fprintf(stdout, "%.9f", *elementOf(tensor, i, j));
  //      if (j + 1 != tensor->shape[1]) {
  //        fprintf(stdout, ", ");
  //      }
  //    }
  //    fprintf(stdout, "]\n");
  //  }
  //  fprintf(stdout, "]\n");
}
