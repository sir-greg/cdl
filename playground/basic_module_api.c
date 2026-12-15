#include "tensor_math.h"
#include <backward_pass.h>
#include <helpers.h>
#include <modules.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

struct NN {
  LinearModule lm1;
  TanhModule tanhm;
  LinearModule lm2;
  SoftmaxModule sm;
  MSELossModule mse;

  Tensor **params;
  size_t param_count;

  Tensor *intermidiates;
  size_t intermidiate_count;
};

void ForwardNN(struct NN *nn, Tensor *input, Tensor *target) {
  LinearForward(nn->intermidiates, &nn->lm1, input);
  TanhForward(nn->intermidiates + 1, &nn->tanhm, nn->intermidiates);
  LinearForward(nn->intermidiates + 2, &nn->lm2, nn->intermidiates + 1);
  SoftmaxForward(nn->intermidiates + 3, &nn->sm, nn->intermidiates + 2);
  MSELossForward(nn->intermidiates + 4, &nn->mse, nn->intermidiates + 3,
                 target);
}

void BackwardNN(struct NN *nn, Tensor *input, Tensor *target, float grad_step) {
  ZeroGrad(input);

  for (int q = 0; q < nn->param_count; ++q) {
    ZeroGrad(nn->params[q]);
  }
  for (int q = 0; q + 1 < nn->intermidiate_count; ++q) {
    ZeroGrad(nn->intermidiates + q);
  }

  FillGrad(nn->intermidiates + nn->intermidiate_count - 1, 1.0);

  MSELossBackward(nn->intermidiates + 4, &nn->mse, nn->intermidiates + 3,
                  target);
  SoftmaxBackward(nn->intermidiates + 3, &nn->sm, nn->intermidiates + 2);
  LinearBackward(nn->intermidiates + 2, &nn->lm2, nn->intermidiates + 1);
  TanhBackward(nn->intermidiates + 1, &nn->tanhm, nn->intermidiates);
  LinearBackward(nn->intermidiates, &nn->lm1, input);

  for (int q = 0; q < nn->param_count; ++q) {
    GradUpdate(nn->params[q], grad_step);
  }
}

void RunNN() {
  Tensor W1, b1, W2, x;
  Tensor y;
  const size_t sz = 32;
  const float mean = 0.0;
  const float dev = 1.0;
  CreateZeros(&y, 2, (size_t[]){sz, 1});
  CreateOnes(&x, 2, (size_t[]){sz, 1});

  CreateRandTensor(&W1, 2, (size_t[]){sz, sz}, mean, dev);
  CreateRandTensor(&W2, 2, (size_t[]){sz, sz}, mean, dev);
  CreateRandTensor(&b1, 2, (size_t[]){sz, 1}, mean, dev);

  struct NN nn;

  InitLinearModule(&nn.lm1, &W1, &b1);
  InitTanhModule(&nn.tanhm);
  InitLinearModule(&nn.lm2, &W2, NULL);
  InitSoftmaxModule(&nn.sm, 0);
  InitMSEModule(&nn.mse);

  Tensor *params[3] = {&W1, &b1, &W2};
  Tensor intermidiates[5];

  nn.params = params;
  nn.param_count = 3;

  nn.intermidiates = intermidiates;
  nn.intermidiate_count = 5;

  CreateEmptyTensor(intermidiates, 2, (size_t[]){sz, 1}); // z_0 = W_1 * x + b_1
  CreateEmptyTensor(intermidiates + 1, 2, (size_t[]){sz, 1}); // z_1 = tanh(z_0)
  CreateEmptyTensor(intermidiates + 2, 2, (size_t[]){sz, 1}); // z_2 = W_2 * z_1
  CreateEmptyTensor(intermidiates + 3, 2,
                    (size_t[]){sz, 1}); // z_3 = softmax(z_2, axis=0)
  CreateEmptyTensor(intermidiates + 4, 2,
                    (size_t[]){1, 1}); // z_4 = sum(z_3 - 0)**2

  float grad_step = 0.01;
  for (int epoch = 0; epoch <= 10000; ++epoch) {
    ForwardNN(&nn, &x, &y);

    if (epoch % 100 == 0) {
      printf("epoch = %i, Loss = %f\n", epoch, Item(intermidiates + 4));
    }

    BackwardNN(&nn, &x, &y, grad_step);
  }

  FreeTensor(&y);
  FreeTensor(&W1);
  FreeTensor(&b1);
  FreeTensor(&W2);
  FreeTensor(&x);
  for (int i = 0; i < 5; ++i) {
    FreeTensor(intermidiates + i);
  }
}

int main() {
  RunNN();
  return 0;
}
