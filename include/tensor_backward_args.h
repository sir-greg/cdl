/*
 * Structs for use in backward functions
 * __term__ argument only for knowing when the tensor arguments end (must be
 * initialized to 0)
 * 
 * !!! Important note: if some tensor arguments are optinonal, and can be NULL then the following rules apply:
 * 1. There is at most one such argument
 * 2. It must be at the end of 
 */

#pragma once
#include <tensor_basic.h>

typedef struct TanhBackwardArgs {
  Tensor *arg;
  Tensor *__term__;
} TanhBackwardArgs;

typedef struct SumBackwardArgs {
  Tensor *arg;
  Tensor *__term__;
  int axis;
} SumBackwardArgs;

typedef struct MeanBackwardArgs {
  Tensor *arg;
  Tensor *__term__;
  int axis;
} MeanBackwardArgs;

typedef struct AffineBackwardArgs {
  Tensor *W;
  Tensor *x;
  Tensor *b;
  Tensor *__term__;
} AffineBackwardArgs;

typedef struct ReLUBackwardArgs {
  Tensor *x;
  Tensor *__term__;
} ReLUBackwardArgs;

typedef struct SoftmaxBackwardArgs {
  Tensor *x;
  Tensor *__term__;
  int axis;
} SoftmaxBackwardArgs;

typedef struct AllocateSliceBackwardArgs {
    Tensor* src;
    Tensor* __term__;
    unsigned shape[2];
    unsigned start[2];
} AllocateSliceBackwardArgs;
