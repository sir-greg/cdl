#include <helpers.h>
#include <string.h>

size_t ArrayProduct(const size_t *array, const size_t array_length) {
  size_t result = 1;
  for (size_t i = 0; i < array_length; ++i) {
    result *= array[i];
  }
  return result;
}

void SizeTFillWith(size_t *array, const size_t array_length,
                   const size_t value) {
  for (size_t i = 0; i < array_length; ++i) {
    array[i] = value;
  }
}

void FloatFillWith(float *array, const size_t array_length, const float value) {
  for (size_t i = 0; i < array_length; ++i) {
    array[i] = value;
  }
}

void FloatFillAP(float *array, const size_t array_length, const float base,
                 const float diff) {
  for (size_t i = 0; i < array_length; ++i) {
    array[i] = base + diff * i;
  }
}

void FillSuffixDefaultOther(size_t *array, const size_t array_length,
                            const size_t *suffix, const size_t suffix_length,
                            const size_t def) {
  SizeTFillWith(array, array_length - suffix_length, def);
  memcpy(array + array_length - suffix_length, suffix,
         suffix_length * sizeof(size_t));
}

void FillStrideByShape(const size_t *shape, const size_t length,
                       size_t *stride) {
  size_t current = 1;
  for (size_t i = length; i > 0; --i) {
    stride[i - 1] = current;
    current *= shape[i - 1];
  }
}
