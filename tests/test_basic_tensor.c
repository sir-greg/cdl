#include "test_helper.h"
#include <assert.h>
#include <tensor.h>

int main() {
  {
    Tensor tensor;
    CreateEmptyTensor(&tensor, 2, (size_t[]){2, 2});

    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 1] == 2,
                "Dimension -1 is not equal to 2");
    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 2] == 2,
                "Dimension -2 is not equal to 2");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION - 2; ++i) {
      TEST_ASSERT(tensor.shape[i] == 1, "Dimension %zu is not equal to 1", i);
    }

    TEST_ASSERT(LenofTensor(&tensor) == 4, "Length of tensor is not 4");
    TEST_ASSERT(SizeofTensor(&tensor) == 4 * sizeof(float),
                "Size of buffer of tensor is not 4 * sizeof(float)");

    FreeTensor(&tensor);
  }

  {
    Tensor tensor;
    CreateTensor(&tensor, 2, (size_t[]){2, 2}, (float[]){1, 2, 3, 4});

    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 1] == 2,
                "Dimension -1 is not equal to 2");
    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 2] == 2,
                "Dimension -2 is not equal to 2");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION - 2; ++i) {
      TEST_ASSERT(tensor.shape[i] == 1, "Dimension %zu is not equal to 1", i);
    }

    TEST_ASSERT(LenofTensor(&tensor) == 4, "Length of tensor is not 4");
    TEST_ASSERT(SizeofTensor(&tensor) == 4 * sizeof(float),
                "Size of buffer of tensor is not 4 * sizeof(float)");

    size_t length = LenofTensor(&tensor);
    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(tensor.data[i] == i + 1,
                  "%zu-th element of tensor is not %zu", i, i + 1)
    }

    FreeTensor(&tensor);
  }

  {
    Tensor tensor;
    CreateZeros(&tensor, 2, (size_t[]){2, 2});

    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 1] == 2,
                "Dimension -1 is not equal to 2");
    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 2] == 2,
                "Dimension -2 is not equal to 2");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION - 2; ++i) {
      TEST_ASSERT(tensor.shape[i] == 1, "Dimension %zu is not equal to 1", i);
    }

    TEST_ASSERT(LenofTensor(&tensor) == 4, "Length of tensor is not 4");
    TEST_ASSERT(SizeofTensor(&tensor) == 4 * sizeof(float),
                "Size of buffer of tensor is not 4 * sizeof(float)");

    size_t length = LenofTensor(&tensor);
    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(tensor.data[i] == 0, "%zu-th element of tensor is not 0", i);
    }

    FreeTensor(&tensor);
  }

  {
    Tensor tensor;
    CreateOnes(&tensor, 2, (size_t[]){2, 2});

    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 1] == 2,
                "Dimension -1 is not equal to 2");
    TEST_ASSERT(tensor.shape[MAX_TENSOR_DIMENSION - 2] == 2,
                "Dimension -2 is not equal to 2");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION - 2; ++i) {
      TEST_ASSERT(tensor.shape[i] == 1, "Dimension %zu is not equal to 1", i);
    }

    TEST_ASSERT(LenofTensor(&tensor) == 4, "Length of tensor is not 4");
    TEST_ASSERT(SizeofTensor(&tensor) == 4 * sizeof(float),
                "Size of buffer of tensor is not 4 * sizeof(float)");

    size_t length = LenofTensor(&tensor);
    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(tensor.data[i] == 1, "%zu-th element of tensor is not 0", i);
    }

    FreeTensor(&tensor);
  }

  {
    Tensor tensor;
    CreateOnes(&tensor, 2, (size_t[]){2, 2});
    Tensor another_tensor;
    EmptyLike(&another_tensor, &tensor);

    TEST_ASSERT(another_tensor.shape[MAX_TENSOR_DIMENSION - 1] == 2,
                "Dimension -1 is not equal to 2");
    TEST_ASSERT(another_tensor.shape[MAX_TENSOR_DIMENSION - 2] == 2,
                "Dimension -2 is not equal to 2");

    for (size_t i = 0; i < MAX_TENSOR_DIMENSION - 2; ++i) {
      TEST_ASSERT(another_tensor.shape[i] == 1,
                  "Dimension %zu is not equal to 1", i);
    }

    TEST_ASSERT(LenofTensor(&another_tensor) == 4,
                "Length of another_tensor is not 4");
    TEST_ASSERT(SizeofTensor(&another_tensor) == 4 * sizeof(float),
                "Size of buffer of another_tensor is not 4 * sizeof(float)");

    FreeTensor(&tensor);
    FreeTensor(&another_tensor);
  }

  {
    Tensor tensor;
    CreateOnes(&tensor, 2, (size_t[]){2, 2});
    ZeroGrad(&tensor);
    const size_t length = LenofTensor(&tensor);
    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(tensor.grad[i] == 0, "%zu-th element of tensor grad is not 0",
                  i);
    }

    FillGrad(&tensor, 1);
    GradUpdate(&tensor, 0.5);

    for (size_t i = 0; i < length; ++i) {
      TEST_ASSERT(tensor.data[i] == 0.5, "%zu-th element of tensor is not 0.5",
                  i);
    }

    FreeTensor(&tensor);
  }

  {
    Tensor tensor;
    CreateOnes(&tensor, 2, (size_t[]){2, 2});
    tensor.data[0] = 324;

    TEST_ASSERT(Item(&tensor) == tensor.data[0],
                "Item return value is not equal to 0th element of tensor")
  }

  return 0;
}
