#include "test_helper.h"
#include <assert.h>
#include <aux_tensor.h>
#include <aux_tensor_ops.h>
#include <helpers.h>
#include <tensor.h>

void TestSameShape() {
  Tensor A, B;
  const float error = 1e-8;

  const size_t rows = 3;
  const size_t cols = 4;
  const size_t sz = rows * cols;

  CreateEmptyTensor(&A, 2, (size_t[]){rows, cols});
  CreateZeros(&B, 2, (size_t[]){rows, cols});

  FloatFillAP(A.data, sz, 1, 1);

  RefAuxTensor refA, refB;

  REF_AUX_TENSOR(&refA, &A);
  REF_AUX_TENSOR(&refB, &B);

  AssignSameShape(&refB, &refA);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], refA.data[i], error),
                "Failed assign same shape");
  }

  AddSameShape(&refB, &refA);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], 2 * refA.data[i], error),
                "Failed add same shape");
  }

  SubSameShape(&refB, &refA);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], refA.data[i], error),
                "Failed sub same shape");
  }

  MulSameShape(&refB, &refA);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], refA.data[i] * refA.data[i], error),
                "Failed mul same shape");
  }

  DivSameShape(&refB, &refA);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], refA.data[i], error),
                "Failed div same shape");
  }

  size_t shape[MAX_TENSOR_DIMENSION];
  size_t stride[MAX_TENSOR_DIMENSION];

  SizeTFillWith(shape, MAX_TENSOR_DIMENSION, 1);
  SizeTFillWith(stride, MAX_TENSOR_DIMENSION, 1);

  PowerSameShapeAdd(
      &refB,
      &(RefAuxTensor){.data = (float[]){2}, .shape = shape, .stride = stride},
      &refA);

  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(
        fequal(refB.data[i], refA.data[i] + refA.data[i] * refA.data[i], error),
        "Failed div same shape");
  }

  PowerSameShapeAssign(
      &refB,
      &(RefAuxTensor){.data = (float[]){2}, .shape = shape, .stride = stride},
      &refA);

  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refB.data[i], refA.data[i] * refA.data[i], error),
                "Failed div same shape");
  }

  float value = 0;
  RefAuxTensor refC;

  refC.data = &value;
  refC.shape = shape;
  refC.stride = stride;

  MSESameShapeAssign(&refC, &refB, &refA);

  for (size_t i = 0; i < sz; ++i) {
    refC.data[0] -=
        (refB.data[i] - refA.data[i]) * (refB.data[i] - refA.data[i]);
  }

  TEST_ASSERT(fequal(refC.data[0], 0, error),
              "Failed MSE same shape: expected 0, got %f", refC.data[0]);

  FreeTensor(&A);
  FreeTensor(&B);
}

void TestScalar() {
  Tensor A;
  const float error = 1e-8;

  const size_t rows = 3;
  const size_t cols = 4;
  const size_t sz = rows * cols;

  CreateZeros(&A, 2, (size_t[]){rows, cols});

  size_t shape[MAX_TENSOR_DIMENSION];
  size_t stride[MAX_TENSOR_DIMENSION];
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
    shape[i] = stride[i] = 1;
  }

  RefAuxTensor refA, refB;
  REF_AUX_TENSOR(&refA, &A);

  RefAuxTensor ref2, ref1;
  ref2.data = (float[]){2};
  ref1.data = (float[]){1};

  ref2.shape = shape;
  ref2.stride = stride;

  ref1.shape = shape;
  ref1.stride = stride;

  AddScalar(&refA, &ref2);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refA.data[i], 2, error), "Failed add scalar");
  }

  SubScalar(&refA, &ref1);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refA.data[i], 1, error), "Failed sub scalar");
  }

  MulScalar(&refA, &ref2);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refA.data[i], 2, error), "Failed mul scalar");
  }

  DivScalar(&refA, &ref2);
  for (size_t i = 0; i < sz; ++i) {
    TEST_ASSERT(fequal(refA.data[i], 1, error), "Failed div scalar");
  }

  FreeTensor(&A);
}

void TestBroadcast() {
  Tensor A;

  const float error = 1e-8;

  const size_t rows = 3;
  const size_t cols = 4;
  const size_t sz = rows * cols;

  CreateZeros(&A, 2, (size_t[]){rows, cols});

  Tensor B;
  CreateEmptyTensor(&B, 2, (size_t[]){1, cols});
  float data[] = {0, 1, 2, 3};
  FillWithData(&B, data);

  RefAuxTensor refB;
  REF_AUX_TENSOR(&refB, &B);

  RefAuxTensor refA;
  REF_AUX_TENSOR(&refA, &A);

  AssignBroadcast(&refA, &refB);

  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         *MATRIX_ELEMENT_PTR(&refB, 0, j), error),
                  "Failed assign broadcast");
    }
  }

  Tensor C;
  CreateEmptyTensor(&C, 2, (size_t[]){rows, 1});
  FillWithData(&C, data);

  RefAuxTensor refC;
  REF_AUX_TENSOR(&refC, &C);

  AddBroadcast(&refA, &refC);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j), i + j, error),
                  "Failed add broadcast");
    }
  }

  SubBroadcast(&refA, &refC);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         *MATRIX_ELEMENT_PTR(&refB, 0, j), error),
                  "Failed sub broadcast");
    }
  }

  MulBroadcast(&refA, &refC);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         *MATRIX_ELEMENT_PTR(&refB, 0, j) * i, error),
                  "Failed mul broadcast")
    }
  }

  size_t shape[MAX_TENSOR_DIMENSION];
  for (size_t i = 0; i < MAX_TENSOR_DIMENSION; ++i) {
    shape[i] = 1;
  }
  AddScalar(&refB, &(RefAuxTensor){
                       .data = (float[]){1}, .shape = shape, .stride = shape});

  Tensor old_A;
  EmptyLike(&old_A, &A);
  RefAuxTensor ref_old_A;
  REF_AUX_TENSOR(&ref_old_A, &old_A);
  AssignSameShape(&ref_old_A, &refA);

  DivBroadcast(&refA, &refB);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         *MATRIX_ELEMENT_PTR(&ref_old_A, i, j) / (j + 1),
                         error),
                  "Failed div broadcast");
    }
  }

  FreeTensor(&old_A);
  FreeTensor(&A);
  FreeTensor(&B);
  FreeTensor(&C);
}

void TestBroadcastBinary() {
  Tensor A;

  const float error = 1e-8;

  const size_t rows = 3;
  const size_t cols = 4;
  const size_t sz = rows * cols;

  CreateZeros(&A, 2, (size_t[]){rows, cols});

  Tensor B;
  CreateOnes(&B, 2, (size_t[]){1, cols});

  Tensor C;
  CreateOnes(&C, 2, (size_t[]){rows, 1});

  RefAuxTensor refB;
  REF_AUX_TENSOR(&refB, &B);

  RefAuxTensor refC;
  REF_AUX_TENSOR(&refC, &C);

  RefAuxTensor refA;
  REF_AUX_TENSOR(&refA, &A);

  SumBroadcastAssign(&refA, &refB, &refC);

  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         *MATRIX_ELEMENT_PTR(&refB, 0, j) +
                             *MATRIX_ELEMENT_PTR(&refC, i, 0),
                         error),
                  "Failed assign broadcast");
    }
  }

  SumBroadcastAdd(&refA, &refB, &refC);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&refA, i, j),
                         2 * (*MATRIX_ELEMENT_PTR(&refB, 0, j) +
                              *MATRIX_ELEMENT_PTR(&refC, i, 0)),
                         error),
                  "Failed assign broadcast");
    }
  }

  FreeTensor(&A);
  FreeTensor(&B);
  FreeTensor(&C);

  const size_t b1 = 3;
  const size_t b2 = 2;
  const size_t k = 5;
  CreateZeros(&A, 4, (size_t[]){b1, b2, rows, cols});
  CreateOnes(&B, 4, (size_t[]){b1, 1, rows, k});
  CreateOnes(&C, 4, (size_t[]){1, b2, k, cols});

  REF_AUX_TENSOR(&refA, &A);
  REF_AUX_TENSOR(&refB, &B);
  REF_AUX_TENSOR(&refC, &C);

  MultiplyBroadcastAssign(&refA, &refB, &refC);
  for (size_t i = 0; i < b1; ++i) {
    for (size_t j = 0; j < b2; ++j) {
      RefAuxTensor curA;
      RefAuxTensor curB;
      RefAuxTensor curC;

      size_t Ashape[MAX_TENSOR_DIMENSION];
      size_t Astart[MAX_TENSOR_DIMENSION];
      FillSuffixDefaultOther(Ashape, MAX_TENSOR_DIMENSION,
                             (size_t[]){rows, cols}, 2, 1);
      FillSuffixDefaultOther(Astart, MAX_TENSOR_DIMENSION,
                             (size_t[]){i, j, 0, 0}, 4, 0);

      size_t Bshape[MAX_TENSOR_DIMENSION];
      size_t Bstart[MAX_TENSOR_DIMENSION];
      FillSuffixDefaultOther(Bshape, MAX_TENSOR_DIMENSION, (size_t[]){rows, k},
                             2, 1);
      FillSuffixDefaultOther(Bstart, MAX_TENSOR_DIMENSION,
                             (size_t[]){i, 0, 0, 0}, 4, 0);

      size_t Cshape[MAX_TENSOR_DIMENSION];
      size_t Cstart[MAX_TENSOR_DIMENSION];
      FillSuffixDefaultOther(Cshape, MAX_TENSOR_DIMENSION, (size_t[]){k, cols},
                             2, 1);
      FillSuffixDefaultOther(Cstart, MAX_TENSOR_DIMENSION,
                             (size_t[]){0, j, 0, 0}, 4, 0);

      REF_SLICE_TENSOR(&curA, &A, Ashape, Astart);
      REF_SLICE_TENSOR(&curB, &B, Bshape, Bstart);
      REF_SLICE_TENSOR(&curC, &C, Cshape, Cstart);

      for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
          float current = 0;
          for (size_t step = 0; step < k; ++step) {
            current += *MATRIX_ELEMENT_PTR(&curB, r, step) *
                       *MATRIX_ELEMENT_PTR(&curC, step, c);
          }
          TEST_ASSERT(fequal(*MATRIX_ELEMENT_PTR(&curA, r, c), current, error),
                      "Failed broadcast multiplication: (%zu, %zu, %zu, %zu)",
                      i, j, r, c);
        }
      }
    }
  }

  FreeTensor(&A);
  FreeTensor(&B);
  FreeTensor(&C);
}

void TestAxisOps() {
  const float error = 1e-8;
  Tensor A;

  const size_t rows = 5;
  const size_t cols = 4;

  CreateEmptyTensor(&A, 2, (size_t[]){rows, cols});
  FloatFillAP(A.data, LenofTensor(&A), 0, 1);

  Tensor B;
  CreateEmptyTensor(&B, 2, (size_t[]){1, cols});

  RefAuxTensor refA, refB;
  REF_AUX_TENSOR(&refA, &A);
  REF_AUX_TENSOR(&refB, &B);

  SumAxis(&refB, &refA, -2);
  for (size_t j = 0; j < refA.shape[MAX_TENSOR_DIMENSION - 1]; ++j) {
    float actual = 0;
    for (size_t k = 0; k < refA.shape[MAX_TENSOR_DIMENSION - 2]; ++k) {
      actual += *MATRIX_ELEMENT_PTR(&refA, k, j);
    }
    float calculated = *MATRIX_ELEMENT_PTR(&refB, 0, j);
    TEST_ASSERT(fequal(actual, calculated, error), "Failed sum axis");
  }
}

int main() {
  TestSameShape();
  TestScalar();
  TestBroadcast();
  TestBroadcastBinary();
  TestAxisOps();
}
