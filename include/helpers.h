#include <stdlib.h>

size_t ArrayProduct(const size_t *array, const size_t array_length);
void FillSuffixDefaultOther(size_t *array, const size_t array_length,
                            const size_t *suffix, const size_t suffix_length,
                            const size_t def);
void SizeTFillWith(size_t *array, const size_t array_length,
                   const size_t value);
void FloatFillWith(float *array, const size_t array_length, const float value);
void FloatFillAP(float *array, const size_t array_length, const float base,
                 const float diff);

void FillStrideByShape(const size_t *shape, const size_t length,
                       size_t *stride);
