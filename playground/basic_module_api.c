#include "tensor_basic.h"
#include "tensor_math.h"
#include <backward_pass.h>
#include <modules.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

struct NN {};

void RunNN() {
  Tensor W1, b1, W2, x;
  Tensor y;
  CreateOnes((unsigned[]){128, 1}, (float[]){1, 1}, &y);
  CreateTensor((unsigned[]){128, 1}, (float[]){, 0.3}, &x);

  CreateEmptyTensor((unsigned[]){128, 128}, &W1);
  CreateEmptyTensor((unsigned[]){128, 128}, &W2);
  CreateEmptyTensor((unsigned[]){128, 1}, &b1);

  LinearModule lm1;
  AllocateLinearModuleRandn((Module *)&lm1, &W1, &b1);
  TanhModule tanhm;
  InitTanhModule((Module *)&tanhm);
  LinearModule lm2;
  AllocateLinearModuleRandn((Module *)&lm2, &W2, NULL);
  SoftmaxModule sm;
  InitSoftmaxModule((Module *)&sm, 0);
  MSELossModule mse;
  InitMSEModule((Module *)&mse, &y);

  Tensor *params[3] = {&W1, &b1, &W2};
  Module *modules[] = {(Module *)&lm1, (Module *)&tanhm, (Module *)&lm2,
                       (Module *)&sm, (Module *)&mse};
  SequentialNonAllocModule seq_module;
  Tensor intermidiates[5];

  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates); // z_0 = W_1 * x + b_1
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates + 1); // z_1 = tanh(z_0)
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates + 2); // z_2 = W_2 * z_1
  CreateEmptyTensor((unsigned[2]){2, 1},
                    intermidiates + 3); // z_3 = softmax(z_2, axis=0)
  CreateEmptyTensor((unsigned[2]){1, 1},
                    intermidiates + 4); // z_4 = sum(z_3 - (1, 1))**2

  InitSequentialNonAllocModule((Module *)&seq_module, modules, intermidiates,
                               5);

  float grad_step = 0.01;
  for (int epoch = 0; epoch < 1000; ++epoch) {

    for (int i = 0; i < 4; ++i) {
      ZeroGrad(intermidiates + i);
    }
    ZeroGrad(&W1);
    ZeroGrad(&W2);
    ZeroGrad(&x);
    ZeroGrad(&b1);
    FillGrad(intermidiates + 4, 1.0);

    ((Module *)&seq_module)
        ->forward(intermidiates + 4, (Module *)&seq_module, &x);

    printf("epoch = %i, Loss = %f\n", epoch, Item(intermidiates + 4));

    ((Module *)&seq_module)
        ->backward((Module *)&seq_module, &x, intermidiates + 4);

    for (int q = 0; q < 3; ++q) {
      for (int i = 0; i < params[q]->shape[0]; ++i) {
        for (int j = 0; j < params[q]->shape[1]; ++j) {
          *elementOf(VIEW_OF_TENSOR(params[q]), i, j) -=
              grad_step * *elementOf(GRAD_VIEW_OF_TENSOR(params[q]), i, j);
        }
      }
    }
  }

  FreeTensor(&y);
  FreeTensor(&W1);
  FreeTensor(&b1);
  FreeTensor(&W2);
  FreeTensor(&x);
  for (int i = 0; i < 5; ++i) {
    FreeTensor(intermidiates + i);
  }
  printf("YO");
}

int main() {
  RunNN();
  return 0;
}
