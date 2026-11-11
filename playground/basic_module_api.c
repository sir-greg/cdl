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
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates);
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates + 1);
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates + 2);
  CreateEmptyTensor((unsigned[2]){2, 1}, intermidiates + 3);
  CreateEmptyTensor((unsigned[2]){1, 1}, intermidiates + 4);
  InitSequentialNonAllocModule((Module *)&seq_module, modules, intermidiates,
                               5);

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
