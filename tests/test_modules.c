#include "test_helper.h"
#include <aux_tensor.h>
#include <helpers.h>
#include <modules.h>
#include <tensor.h>

const float error = 1e-8;

void TestLinear() {
  Tensor W;
  Tensor b;
  const size_t rows = 3;
  const size_t cols = 4;

  CreateOnes(&W, 2, (size_t[]){rows, cols});
  CreateOnes(&b, 2, (size_t[]){1, cols});

  LinearModule lm;

  Tensor x;
  const size_t hidden = 5;

  CreateOnes(&x, 2, (size_t[]){hidden, rows});
  InitLinearModule(&lm, &W, &b);

  Tensor dst;
  CreateEmptyTensor(&dst, 2, (size_t[]){hidden, cols});

  LinearForward(&dst, &lm, &x);

  for (size_t i = 0; i < hidden * cols; ++i) {
    TEST_ASSERT(fequal(dst.data[i], 4.0, error), "Failed Linear module");
  }

  FreeTensor(&W);
  FreeTensor(&b);
  FreeTensor(&x);
  FreeTensor(&dst);
}

void TestTanh() {
  const size_t rows = 3;
  const size_t cols = 4;

  TanhModule tm;

  Tensor x;

  CreateOnes(&x, 2, (size_t[]){rows, cols});
  InitTanhModule(&tm);

  Tensor dst;
  CreateEmptyTensor(&dst, 2, (size_t[]){rows, cols});

  TanhForward(&dst, &tm, &x);

  float tanh1 = tanh(1);

  for (size_t i = 0; i < rows * cols; ++i) {
    TEST_ASSERT(fequal(dst.data[i], tanh1, error), "Failed Tanh module");
  }

  FreeTensor(&x);
  FreeTensor(&dst);
}

void TestSoftmax() {
  const size_t rows = 3;
  const size_t cols = 4;

  SoftmaxModule sm;
  Tensor x;

  CreateEmptyTensor(&x, 2, (size_t[]){rows, cols});
  FloatFillAP(x.data, rows * cols, 0, 1);

  InitSoftmaxModule(&sm, -1);

  Tensor dst;
  CreateEmptyTensor(&dst, 2, (size_t[]){rows, cols});

  SoftmaxForward(&dst, &sm, &x);

  for (size_t i = 0; i < rows; ++i) {
    float mx = 0;
    for (size_t j = 0; j < cols; ++j) {
      mx = (mx > *MATRIX_ELEMENT_PTR(&x, i, j)) ? mx
                                                : *MATRIX_ELEMENT_PTR(&x, i, j);
    }

    float sm = 0;
    for (size_t j = 0; j < cols; ++j) {
      sm += expf(*MATRIX_ELEMENT_PTR(&x, i, j) - mx);
    }

    for (size_t j = 0; j < cols; ++j) {
      TEST_ASSERT(fequal(expf(*MATRIX_ELEMENT_PTR(&x, i, j) - mx) / sm,
                         *MATRIX_ELEMENT_PTR(&dst, i, j), error),
                  "Failed softmax module");
    }
  }

  FreeTensor(&x);
  FreeTensor(&dst);
}

void TestMSELoss() {
  const size_t len = 4;

  MSELossModule mse_m;
  Tensor x;
  Tensor y;

  CreateEmptyTensor(&x, 2, (size_t[]){len, 1});
  CreateEmptyTensor(&y, 2, (size_t[]){len, 1});

  FloatFillAP(x.data, len, 0, 1);
  FloatFillAP(y.data, len, 3, -1);

  InitMSEModule(&mse_m);

  Tensor dst;
  CreateEmptyTensor(&dst, 2, (size_t[]){1, 1});

  MSELossForward(&dst, &mse_m, &y, &x);

  TEST_ASSERT(fequal(Item(&dst), 20.0, error), "Failed mse module");

  FreeTensor(&x);
  FreeTensor(&y);
  FreeTensor(&dst);
}

int main() {
  TestLinear();
  TestTanh();
  TestSoftmax();
  TestMSELoss();
}
