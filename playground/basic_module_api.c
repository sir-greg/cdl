#include "tensor_basic.h"
#include <backward_pass.h>
#include <modules.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void RunNN() {
  Tensor W1, b1, W2, x;
  Tensor y;
  CreateTensor((unsigned[]){2, 1}, (float[]){-0.2, 0.3}, &x);
  CreateTensor((unsigned[]){2, 2}, (float[]){-0.2, 0.3, 0.4, 0.5}, &W1);
  CreateTensor((unsigned[]){2, 1}, (float[]){-0.2, 0.3}, &b1);
  CreateTensor((unsigned[]){2, 2}, (float[]){-0.2, 0.3, 0.4, 0.5}, &W2);
  CreateTensor((unsigned[]){2, 1}, (float[]){1, 1}, &y);

  LinearModule lm1;
  InitLinearModule((Module *)&lm1, &W1, &b1);
  TanhModule tanhm;
  InitTanhModule((Module *)&tanhm);
  LinearModule lm2;
  InitLinearModule((Module *)&lm2, &W2, NULL);
  SoftmaxModule sm;
  InitSoftmaxModule((Module *)&sm, 0);
  MSELossModule mse;
  InitMSEModule((Module *)&mse, &y);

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
  ((Module *)&seq_module)
      ->forward(intermidiates + 4, (Module *)&seq_module, &x);

  FillGrad(intermidiates + 4, 1);

  ((Module *)&seq_module)
      ->backward((Module *)&seq_module, &x, intermidiates + 4);

  // print(&x);
  // print(&W1);
  // print(&b1);
  // print(&W2);


  for (int i = 0; i < 5; ++i) {
    print(intermidiates + i);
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
