#include <aux_tensor.h>
#include <debug_utils.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor_backward_args.h>
#include <tensor.h>
#include <tensor_math.h>

void AllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                   Tensor *src) {
  Zerofy(VIEW_OF_TENSOR(dst));
  InPlaceAllocateSlice(VIEW_OF_TENSOR(dst), shape, start, VIEW_OF_TENSOR(src));
}

void Affine(Tensor *dst, Tensor *W, Tensor *x, Tensor *b) {
  AuxTensor data_dst;
  AuxTensor data_w;
  AuxTensor data_x;
  AuxTensor data_b;

  INIT_VIEW_OF_TENSOR(&data_dst, dst);
  INIT_VIEW_OF_TENSOR(&data_w, W);
  INIT_VIEW_OF_TENSOR(&data_x, x);

  InPlaceMultiplyAdd(&data_dst, &data_w, &data_x);
  if (b) {
    INIT_VIEW_OF_TENSOR(&data_b, b);
    InPlaceAddition(&data_dst, &data_b);
  }
}
