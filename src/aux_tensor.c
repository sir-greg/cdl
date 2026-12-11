#include <aux_tensor.h>
#include <helpers.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void FillZeros(AuxTensor *tensor) {
  memset(tensor->data, 0, SizeofAuxTensor(tensor));
}

void FillWith(AuxTensor *tensor, float value) {
  FloatFillWith(tensor->data, LenofAuxTensor(tensor), value);
}

void RefFillZeros(RefAuxTensor *tensor) {
  memset(tensor->data, 0, SizeofRefAuxTensor(tensor));
}

void RefFillWith(RefAuxTensor *tensor, float value) {
  FloatFillWith(tensor->data, LenofRefAuxTensor(tensor), value);
}

size_t SizeofAuxTensor(const AuxTensor *tensor) {
  return LenofAuxTensor(tensor) * sizeof(float);
}

size_t LenofAuxTensor(const AuxTensor *tensor) {
  return ArrayProduct(tensor->shape, MAX_TENSOR_DIMENSION);
}

size_t SizeofRefAuxTensor(const RefAuxTensor *tensor) {
  return LenofRefAuxTensor(tensor) * sizeof(float);
}

size_t LenofRefAuxTensor(const RefAuxTensor *tensor) {
  return ArrayProduct(tensor->shape, MAX_TENSOR_DIMENSION);
}
