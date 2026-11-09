#include "tensor_math.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

int _compareTensorPointers(const void *first, const void *second) {
  if (*(const Tensor **)first < *(const Tensor **)second) {
    return -1;
  } else if (*(const Tensor **)first > *(const Tensor **)second) {
    return 1;
  }
  return 0;
}

void _dfs_comp_top_sort(Tensor *t, Tensor **topsort, Tensor **sorted_tensors,
                        bool *marked, unsigned count_tensors, unsigned *pos) {
  if (!t) {
    return;
  }

  Tensor **it = (Tensor **)bsearch(&t, sorted_tensors, count_tensors,
                                   sizeof(Tensor *), _compareTensorPointers);
  if (it == NULL) {
    printf("This tensor doesn't belong in graph");
    exit(1);
  }
  if (marked[it - sorted_tensors]) {
    return;
  }
  marked[it - sorted_tensors] = true;
  Tensor **child = (Tensor **)t->backward_args;
  if (child) {
    while (*child) {
      _dfs_comp_top_sort(*child, topsort, sorted_tensors, marked, count_tensors,
                         pos);
      ++child;
    }
  }
  topsort[*pos] = t;
  ++*pos;
}

void ZeroGradTensors(Tensor **all_tensors) {
  for (Tensor **t = all_tensors; *t; ++t) {
    ZeroGrad(*t);
  }
}

Tensor **Backward(Tensor *tensor, Tensor **rev_topsort, Tensor **all_tensors) {
  if (!rev_topsort) {
    unsigned sz = 0;
    {
      Tensor **child = all_tensors;
      while (*child) {
        ++sz;
        ++child;
      }
    }
    qsort(all_tensors, sz, sizeof(Tensor *), _compareTensorPointers);
    rev_topsort = (Tensor **)malloc((sz + 1) * sizeof(Tensor *));

    bool *marked = (bool *)malloc(sz * sizeof(bool));
    memset(marked, 0, sz * sizeof(bool));

    unsigned pos = 0;
    _dfs_comp_top_sort(tensor, rev_topsort, all_tensors, marked, sz, &pos);
    free(marked);

    for (int i = 0; i < pos / 2; ++i) {
      Tensor *tmp = rev_topsort[i];
      rev_topsort[i] = rev_topsort[pos - i - 1];
      rev_topsort[pos - i - 1] = tmp;
    }

    for (int i = 0; i < pos; ++i) {
      printf("%p\n", rev_topsort[i]);
    }

    rev_topsort[pos] = NULL;
  }

  FillGrad(tensor, 1.0);
  for (Tensor **t = rev_topsort; *t; ++t) {
    if ((*t)->backward) {
      (*t)->backward(*t);
    }
  }

  return rev_topsort;
}

int main() {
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
  return 0;
}
