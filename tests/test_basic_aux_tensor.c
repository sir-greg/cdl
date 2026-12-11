#include "test_helper.h"
#include <assert.h>
#include <aux_tensor.h>
#include <tensor.h>

int main() {
  const float error = 1e-8;
  {
    Tensor tensor;
    CreateTensor(&tensor, 2, (size_t[]){2, 2}, (float[]){1, 2, 3, 4});

    AuxTensor aux_tensor;
    RefAuxTensor ref_tensor;

    INIT_VIEW_OF_TENSOR(&aux_tensor, &tensor);
    REF_AUX_TENSOR(&ref_tensor, &tensor);

    TEST_ASSERT(ref_tensor.shape == tensor.shape,
                "Reference shape pointer is different");
    TEST_ASSERT(ref_tensor.stride == tensor.stride,
                "Reference stride pointer is different");
    TEST_ASSERT(ref_tensor.data == tensor.data,
                "Reference data pointer is different");

    TEST_ASSERT(aux_tensor.data == tensor.data,
                "AuxTensor data pointer is different");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
      TEST_ASSERT(aux_tensor.shape[i] == tensor.shape[i],
                  "Dimension %zu of aux_tensor is not equal to the same "
                  "dimension of tensor",
                  i);
    }

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
      TEST_ASSERT(aux_tensor.stride[i] == tensor.stride[i],
                  "Dimension %zu of aux_tensor is not equal to the same "
                  "dimension of tensor",
                  i);
    }

    TEST_ASSERT(LenofAuxTensor(&aux_tensor) == 4,
                "Length of aux_tensor is not 4");
    TEST_ASSERT(SizeofAuxTensor(&aux_tensor) == 4 * sizeof(float),
                "Size of buffer of aux_tensor is not 4 * sizeof(float)");

    TEST_ASSERT(LenofRefAuxTensor(&ref_tensor) == 4,
                "Length of aux_tensor is not 4");
    TEST_ASSERT(SizeofRefAuxTensor(&ref_tensor) == 4 * sizeof(float),
                "Size of buffer of aux_tensor is not 4 * sizeof(float)");

    FillZeros(&aux_tensor);

    const size_t length = LenofAuxTensor(&aux_tensor);
    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(fequal(aux_tensor.data[i], 0, error),
                  "%zu-th element of tensor is not 0", i);
    }

    FillWith(&aux_tensor, 1);

    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(fequal(aux_tensor.data[i], 1, error),
                  "%zu-th element of tensor is not 1", i);
    }

    RefFillZeros(&ref_tensor);

    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(fequal(ref_tensor.data[i], 0, error),
                  "%zu-th element of tensor is not 0", i);
    }

    RefFillWith(&ref_tensor, 1);

    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(fequal(ref_tensor.data[i], 1, error),
                  "%zu-th element of tensor is not 1", i);
    }

    FreeTensor(&tensor);
  }
  return 0;
}
