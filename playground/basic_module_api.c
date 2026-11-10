#include <backward_pass.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>
#include <modules.h>

void RunNN() {
  Tensor W1, b1, W2, x;
  CreateTensor((int[]){2, 1}, (float[]){-0.2, 0.3}, &x);
  CreateTensor((int[]){2, 2}, (float[]){-0.2, 0.3, 0.4, 0.5}, &W1);
  CreateTensor((int[]){2, 1}, (float[]){-0.2, 0.3}, &b1);
  CreateTensor((int[]){2, 2}, (float[]){-0.2, 0.3, 0.4, 0.5}, &W2);

  Tensor z1;
  InitFromAffine(&z1, &W1, &x, &b1);

  Tensor q;
  InitFromTanh(&q, &z1);

  Tensor z2;
  InitFromAffine(&z2, &W2, &q, NULL);

  Tensor L;
  InitFromSoftmax(&L, &z2, 0);

  Tensor Loss;
  InitFromAllocateSlice(&Loss, (unsigned[]){1, 1}, (unsigned[]){0, 0}, &L);

  LinearModule lm1;
  InitLinearModuleRandn((Module*)&lm1, &W1, &b1);
  TanhModule tanhm;
  InitTanhModule((Module*)&tanhm);
  LinearModule lm2;
  InitLinearModuleRandn((Module*)&lm2, &W2, NULL);
  SoftmaxModule sm;
  InitSoftmaxModule((Module*)&sm, 0);
  Module* modules[] = {
      (&LinearModule){.W = W1, .b = b1}
  }

  printf("&x = %p\n", &x);
  printf("&W1 = %p\n", &W1);
  printf("&b1 = %p\n", &b1);
  printf("&W2 = %p\n", &W2);
  printf("&z1 = %p\n", &z1);
  printf("&q = %p\n", &q);
  printf("&z2 = %p\n", &z2);
  printf("&L = %p\n", &L);
  printf("&Loss = %p\n", &Loss);

  const unsigned tensor_count = 9;
  Tensor **all_tensors =
      (Tensor **)malloc((tensor_count + 1) * sizeof(Tensor *));
  all_tensors[0] = &x;
  all_tensors[1] = &W1;
  all_tensors[2] = &b1;
  all_tensors[3] = &W2;
  all_tensors[4] = &z1;
  all_tensors[5] = &q;
  all_tensors[6] = &z2;
  all_tensors[7] = &L;
  all_tensors[8] = &Loss;
  all_tensors[9] = NULL;
  Tensor **rev_top_sort = Backward(&Loss, NULL, all_tensors);

  printf("x\n");
  print(&x);
  printf("w1\n");
  print(&W1);
  printf("b1\n");
  print(&b1);
  printf("w2\n");
  print(&W2);
  printf("z1\n");
  print(&z1);
  printf("q\n");
  print(&q);
  printf("z2\n");
  print(&z2);
  printf("L\n");
  print(&L);
  printf("Loss\n");
  print(&Loss);

  FreeTensor(&W1);
  FreeTensor(&b1);
  FreeTensor(&W2);
  FreeTensor(&x);
  FreeTensor(&z1);
  FreeTensor(&q);
  FreeTensor(&z2);
  FreeTensor(&L);
  FreeTensor(&Loss);
  free(rev_top_sort);
  free(all_tensors);

  printf("YO");
}

int main() {
  RunNN();
  return 0;
}
