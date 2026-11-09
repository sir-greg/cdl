#include <aux_tensor.h>
#include <debug_utils.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor_backward_args.h>
#include <tensor_basic.h>
#include <tensor_math.h>

#define REM_ARG(field) (args->field = (field))
#define REM_MEMCPY(field, size) (memcpy(args->field, field, size))

#define REM_BACKWARD(tensor, func, ...)                                        \
  do {                                                                         \
    if (!tensor->no_grad) {                                                    \
      func##BackwardArgs *args =                                               \
          (func##BackwardArgs *)malloc(sizeof(func##BackwardArgs));            \
      (void)(__VA_ARGS__);                                                     \
      args->__term__ = NULL;                                                   \
      tensor->backward_args = (void *)args;                                    \
      tensor->backward = &func##Backward;                                      \
    }                                                                          \
  } while (0);

void TanhBackward(Tensor *tensor) {
  TanhBackwardArgs *args = (TanhBackwardArgs *)(tensor->backward_args);
  Tensor *arg = args->arg;
  for (unsigned i = 0; i < arg->shape[0]; ++i) {
    for (unsigned j = 0; j < arg->shape[1]; ++j) {
      *elementOf(GRAD_VIEW_OF_TENSOR(arg), i, j) +=
          (1 - *elementOf(VIEW_OF_TENSOR(tensor), i, j) *
                   *elementOf(VIEW_OF_TENSOR(tensor), i, j)) *
          *elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j);
    }
  }
}

void Tanh(Tensor *dst, Tensor *arg) {
  for (unsigned i = 0; i < arg->shape[0]; ++i) {
    for (unsigned j = 0; j < arg->shape[1]; ++j) {
      *elementOf(VIEW_OF_TENSOR(dst), i, j) =
          tanh(*elementOf(VIEW_OF_TENSOR(arg), i, j));
    }
  }

  REM_BACKWARD(dst, Tanh, REM_ARG(arg));
}

void Sum(Tensor *dst, Tensor *arg, int axis) {
  Zerofy(VIEW_OF_TENSOR(dst));
  InPlaceSum(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(arg), axis);

  REM_BACKWARD(dst, Sum, REM_ARG(arg), REM_ARG(axis));
}

void AllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                   Tensor *src) {
  Zerofy(VIEW_OF_TENSOR(dst));
  InPlaceAllocateSlice(VIEW_OF_TENSOR(dst), shape, start, VIEW_OF_TENSOR(src));

  REM_BACKWARD(dst, AllocateSlice, REM_ARG(src),
               REM_MEMCPY(shape, sizeof(unsigned) * 2),
               REM_MEMCPY(start, sizeof(unsigned) * 2));
}

void SumBackward(Tensor *tensor) {
  SumBackwardArgs *args = (SumBackwardArgs *)tensor->backward_args;
  Tensor *arg = args->arg;
  int axis = args->axis;

  InPlaceAdditionBroadcast(GRAD_VIEW_OF_TENSOR(arg),
                           GRAD_VIEW_OF_TENSOR(tensor));
}

void Mean(Tensor *dst, Tensor *arg, int axis) {
  Zerofy(VIEW_OF_TENSOR(dst));
  InPlaceSum(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(arg), axis);
  InPlaceMultiplyScalar(VIEW_OF_TENSOR(dst),
                        &(AuxTensor){
                            .data = (float[]){1.0 / arg->shape[axis]},
                            .shape = (unsigned[]){1, 1},
                            .stride = (unsigned[]){1, 1},
                        });

  REM_BACKWARD(dst, Mean, REM_ARG(arg), REM_ARG(axis));
}

void MeanBackward(Tensor *tensor) {
  MeanBackwardArgs *args = (MeanBackwardArgs *)tensor->backward_args;
  Tensor *arg = args->arg;
  int axis = args->axis;

  InPlaceAdditionBroadcast(GRAD_VIEW_OF_TENSOR(arg),
                           GRAD_VIEW_OF_TENSOR(tensor));

  InPlaceMultiplyScalar(GRAD_VIEW_OF_TENSOR(arg),
                        &(AuxTensor){.data = (float[]){1 / arg->shape[axis]},
                                     .shape = (unsigned[]){1, 1},
                                     .stride = (unsigned[]){1, 1}});
}

// W @ input + b
void Affine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b) {
  Zerofy(VIEW_OF_TENSOR(dst));

  InPlaceMultiply(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(W), VIEW_OF_TENSOR(x));
  if (b) {
    InPlaceAddition(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(b));
  }
  REM_BACKWARD(dst, Affine, REM_ARG(W), REM_ARG(x), REM_ARG(b));
}

void AffineBackward(Tensor *tensor) {
  AffineBackwardArgs *args = (AffineBackwardArgs *)tensor->backward_args;
  Tensor *W = args->W;
  Tensor *x = args->x;
  Tensor *b = args->b;

  InPlaceMultiply(GRAD_VIEW_OF_TENSOR(x), VIEW_OF_TENSOR_T(W),
                  GRAD_VIEW_OF_TENSOR(tensor));

  InPlaceMultiply(GRAD_VIEW_OF_TENSOR(W), GRAD_VIEW_OF_TENSOR(tensor),
                  VIEW_OF_TENSOR_T(x));
  if (b)
    InPlaceAddition(GRAD_VIEW_OF_TENSOR(b), GRAD_VIEW_OF_TENSOR(tensor));
}

void ReLU(Tensor *dst, Tensor *x) {
  Zerofy(GRAD_VIEW_OF_TENSOR(x));
  InPlaceReLU(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(x));
  REM_BACKWARD(dst, ReLU, REM_ARG(x));
}

void ReLUBackward(Tensor *tensor) {
  ReLUBackwardArgs *args = (ReLUBackwardArgs *)(tensor->backward_args);
  Tensor *x = args->x;
  InPlaceReLU(GRAD_VIEW_OF_TENSOR(x), GRAD_VIEW_OF_TENSOR(tensor));
}

void Softmax(Tensor *dst, Tensor *x, int axis) {
  InPlaceSoftmax(VIEW_OF_TENSOR(dst), VIEW_OF_TENSOR(x), axis);
  REM_BACKWARD(dst, Softmax, REM_ARG(x), REM_ARG(axis));
}

void SoftmaxBackward(Tensor *tensor) {
  SoftmaxBackwardArgs *args = (SoftmaxBackwardArgs *)tensor->backward_args;
  Tensor *x = args->x;
  int axis = args->axis;
  if (axis == 0) {
    for (int j = 0; j < x->shape[1]; ++j) {
      float mult = 0.0;
      for (int i = 0; i < x->shape[0]; ++i) {
        mult += *elementOf(VIEW_OF_TENSOR(tensor), i, j) *
                *elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j);
      }
      for (int i = 0; i < x->shape[0]; ++i) {
        *elementOf(GRAD_VIEW_OF_TENSOR(x), i, j) +=
            *elementOf(VIEW_OF_TENSOR(tensor), i, j) *
            (*elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j) - mult);
      }
    }
  } else if (axis == 1) {
    for (int i = 0; i < x->shape[0]; ++i) {
      float mult = 0.0;
      for (int j = 0; j < x->shape[1]; ++j) {
        mult += *elementOf(VIEW_OF_TENSOR(tensor), i, j) *
                *elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j);
      }
      for (int j = 0; j < x->shape[1]; ++j) {
        *elementOf(GRAD_VIEW_OF_TENSOR(x), i, j) +=
            *elementOf(VIEW_OF_TENSOR(tensor), i, j) *
            (*elementOf(GRAD_VIEW_OF_TENSOR(tensor), i, j) - mult);
      }
    }
  }
}

void AllocateSliceBackward(Tensor *tensor) {
  AllocateSliceBackwardArgs *args =
      (AllocateSliceBackwardArgs *)(tensor->backward_args);
  Tensor *src = args->src;
  unsigned shape[2];
  unsigned start[2];
  memcpy(shape, args->shape, sizeof(unsigned) * 2);
  memcpy(start, args->start, sizeof(unsigned) * 2);

  memset(GRAD_VIEW_OF_TENSOR(src), 0, SizeofTensor(src));
  for (unsigned i = 0; i < shape[0]; ++i) {
    for (unsigned j = 0; j < shape[1]; ++j) {
      *elementOf(GRAD_VIEW_OF_TENSOR(src), i + start[0], j + start[1]) = 1.0;
    }
  }
}

void InitFromTanh(Tensor *dst, Tensor *input) {
  EmptyLike(dst, input);
  Tanh(dst, input);
}

void InitFromSum(Tensor *dst, Tensor *input, int axis) {
  if (axis == 0) {
    CreateEmptyRow(input->shape[1], dst);
  } else {
    CreateEmptyColumn(input->shape[0], dst);
  }
  Sum(dst, input, axis);
}

void InitFromMean(Tensor *dst, Tensor *input, int axis) {
  if (axis == 0) {
    CreateEmptyRow(input->shape[1], dst);
  } else {
    CreateEmptyColumn(input->shape[0], dst);
  }
  Mean(dst, input, axis);
}

void InitFromAffine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b) {
  CreateEmptyTensor((unsigned[]){W->shape[0], x->shape[1]}, dst);
  Affine(dst, W, x, b);
}

void InitFromReLU(Tensor *dst, Tensor *x) {
  EmptyLike(dst, x);
  ReLU(dst, x);
}

void InitFromSoftmax(Tensor *dst, Tensor *x, int axis) {
  EmptyLike(dst, x);
  Softmax(dst, x, axis);
}

void InitFromAllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                           Tensor *src) {
  CreateEmptyTensor(shape, dst);
  AllocateSlice(dst, shape, start, src);
}
