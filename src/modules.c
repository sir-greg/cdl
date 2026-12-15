#include "aux_tensor_helpers.h"
#include <aux_tensor.h>
#include <aux_tensor_ops.h>
#include <math.h>
#include <modules.h>
#include <rand.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

void ZeroGradTensors(Tensor **all_tensors) {
  for (Tensor **t = all_tensors; *t; ++t) {
    ZeroGrad(*t);
  }
}

void LinearForward(Tensor *dst, LinearModule *module, Tensor *input) {
  RefAuxTensor dst_data;
  RefAuxTensor input_data;
  RefAuxTensor w_data;
  RefAuxTensor b_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);
  REF_AUX_TENSOR(&w_data, module->W);
  if (module->b == NULL) {
    AffineBroadcastAssign(&dst_data, &input_data, &w_data, NULL);
  } else {
    REF_AUX_TENSOR(&b_data, module->b);
    AffineBroadcastAssign(&dst_data, &input_data, &w_data, &b_data);
  }
}

void TanhForward(Tensor *dst, TanhModule *module, Tensor *input) {
  RefAuxTensor dst_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);

  TanhAssign(&dst_data, &input_data);
}

void SoftmaxForward(Tensor *dst, SoftmaxModule *module, Tensor *input) {
  RefAuxTensor dst_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);

  SoftmaxAxis(&dst_data, &input_data, module->axis);
}

void MSELossForward(Tensor *dst, MSELossModule *module, Tensor *input,
                    Tensor *target) {
  RefAuxTensor dst_data;
  RefAuxTensor target_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&target_data, target);
  REF_AUX_TENSOR(&input_data, input);

  MSESameShapeAssign(&dst_data, &input_data, &target_data);
}

void CrossEntropyForward(Tensor *dst, CrossEntropyModule *module, Tensor *input,
                         Tensor *target) {
  RefAuxTensor dst_data;
  RefAuxTensor target_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&target_data, target);
  REF_AUX_TENSOR(&input_data, input);

  CESameShapeAssign(&dst_data, &input_data, &target_data);
}

// void LinearGetParams(Module *module, Tensor **param_list, size_t *count) {
//   if (!param_list) {
//     *count += 2;
//   } else {
//     param_list[*count] = ((LinearModule *)module)->W;
//     *count += 1;
//     param_list[*count] = ((LinearModule *)module)->b;
//     *count += 1;
//   }
// }
//
// void SequentialNonAllocGetParams(Module *module, Tensor **param_list,
//                                  size_t *count) {
//   SequentialNonAllocModule *seq_m = (SequentialNonAllocModule *)module;
//   for (int i = 0; i < seq_m->module_count; ++i) {
//     Module *m = *(seq_m->module_list + i);
//     if (m->get_params)
//       m->get_params(m, NULL, count);
//   }
// }

void LinearBackward(Tensor *dst, LinearModule *module, Tensor *input) {
  Tensor *W = module->W;
  Tensor *b = module->b;

  RefAuxTensor grad_input;
  REF_GRAD_AUX_TENSOR(&grad_input, input);

  AuxTensor _data_w_t;
  INIT_VIEW_OF_TENSOR_T(&_data_w_t, W, MAX_TENSOR_DIMENSION - 2,
                        MAX_TENSOR_DIMENSION - 1);

  RefAuxTensor data_w_t;
  REF_AUX_TENSOR(&data_w_t, &_data_w_t);

  RefAuxTensor grad_dst;
  REF_GRAD_AUX_TENSOR(&grad_dst, dst);

  AuxTensor _data_input_t;
  INIT_VIEW_OF_TENSOR_T(&_data_input_t, input, MAX_TENSOR_DIMENSION - 2,
                        MAX_TENSOR_DIMENSION - 1);

  RefAuxTensor data_input_t;
  REF_AUX_TENSOR(&data_input_t, &_data_input_t);

  RefAuxTensor grad_w;
  REF_GRAD_AUX_TENSOR(&grad_w, W);

  MultiplyBroadcastAdd(&grad_input, &data_w_t, &grad_dst);

  MultiplyBroadcastAdd(&grad_w, &grad_dst, &data_input_t);
  if (b) {
    RefAuxTensor grad_b;
    REF_GRAD_AUX_TENSOR(&grad_b, b);
    AddBroadcast(&grad_b, &grad_dst);
  }
}

void TanhBackward(Tensor *dst, TanhModule *module, Tensor *input) {
  const size_t length = LenofTensor(input);
  for (size_t i = 0; i < length; ++i) {
    input->grad[i] += (1 - dst->data[i] * dst->data[i]) * dst->grad[i];
  }
}

static inline void _softmax_backward_op(RefAuxTensor *grad_input_subiter,
                                        RefAuxTensor *data_output_subiter,
                                        RefAuxTensor *grad_output_subiter,
                                        int axis) {
  float mult = 0.0;

  float *old_grad_output = grad_output_subiter->data;
  float *old_data_output = data_output_subiter->data;

  for (int i = 0; i < grad_input_subiter->shape[axis]; ++i) {
    mult += *data_output_subiter->data * *grad_output_subiter->data;
    MOVE_ALONG(grad_output_subiter, axis);
    MOVE_ALONG(data_output_subiter, axis);
  }

  grad_output_subiter->data = old_grad_output;
  data_output_subiter->data = old_data_output;

  for (int i = 0; i < grad_input_subiter->shape[axis]; ++i) {
    *grad_input_subiter->data +=
        *data_output_subiter->data * (*grad_output_subiter->data - mult);
    MOVE_ALONG(grad_output_subiter, axis);
    MOVE_ALONG(data_output_subiter, axis);
    MOVE_ALONG(grad_input_subiter, axis);
  }
}

void SoftmaxBackward(Tensor *dst, SoftmaxModule *module, Tensor *input) {
  int axis = module->axis;

  RefAuxTensor grad_input_iter;
  REF_GRAD_AUX_TENSOR(&grad_input_iter, input);

  RefAuxTensor grad_dst_iter;
  REF_GRAD_AUX_TENSOR(&grad_dst_iter, dst);

  RefAuxTensor data_dst_iter;
  REF_AUX_TENSOR(&data_dst_iter, dst);

  if (axis < 0) {
    axis += MAX_TENSOR_DIMENSION;
  }

  size_t index[MAX_TENSOR_DIMENSION];
  memset(index, 0, sizeof(size_t) * MAX_TENSOR_DIMENSION);

  const size_t length =
      LenofRefAuxTensor(&grad_input_iter) / grad_input_iter.shape[axis];

  RefAuxTensor grad_input_subiter;
  RefAuxTensor grad_dst_subiter;
  RefAuxTensor data_dst_subiter;
  for (size_t i = 0; i < length; ++i) {
    REF_AUX_TENSOR(&grad_input_subiter, &grad_input_iter);
    REF_AUX_TENSOR(&grad_dst_subiter, &grad_dst_iter);
    REF_AUX_TENSOR(&data_dst_subiter, &data_dst_iter);

    _softmax_backward_op(&grad_input_subiter, &data_dst_subiter,
                         &grad_dst_subiter, axis);
    if (i + 1 != length) {
      AxisWalkRegular(index,
                      (RefAuxTensor *[4]){&grad_input_iter, &grad_dst_iter,
                                          &data_dst_iter, NULL},
                      axis);
    }
  }
}

void MSELossBackward(Tensor *dst, MSELossModule *module, Tensor *input,
                     Tensor *target) {
  const size_t length = LenofTensor(input);
  for (size_t i = 0; i < length; ++i) {
    input->grad[i] +=
        2 * (input->data[i] - target->data[i]) * dst->grad[0] / length;
  }
}

void CrossEntropyBackward(Tensor *dst, CrossEntropyModule *module,
                          Tensor *input, Tensor *target) {
  const size_t length = LenofTensor(input);
  for (size_t i = 0; i < length; ++i) {
    input->grad[i] +=
        -(target->data[i] / input->data[i]) * dst->grad[0] / length;
  }
}

// void SequentialNonAllocBackward(Module *module, Tensor *input,
//                                     Tensor *output) {
//   SequentialNonAllocModule *sm = (SequentialNonAllocModule *)module;
//   Tensor *cur = output;
//
//   for (size_t k = sm->module_count; k - 1 > 0; --k) {
//     sm->module_list[k - 1]->backward(sm->module_list[k - 1],
//                                      sm->intermidiates + k - 2,
//                                      sm->intermidiates + k - 1);
//   }
//   sm->module_list[0]->backward(sm->module_list[0], input, sm->intermidiates);
// }

void InitLinearModule(LinearModule *dst, Tensor *W, Tensor *b) {
  dst->W = W;
  dst->b = b;
}

void AllocateLinearModuleRandn(LinearModule *dst, Tensor *W, Tensor *b) {
  dst->W = W;
  randn_tensor(dst->W, 0, 1);

  dst->b = b;
  if (b != NULL) {
    randn_tensor(dst->b, 0, 1);
  }
}

void InitLinearModuleRandn(LinearModule *dst, Tensor *W, Tensor *b) {
  dst->W = W;
  randn_tensor(dst->W, 0, 1);

  dst->b = b;
  if (b->shape[0] > 0 && b->shape[1] > 0) {
    dst->b = b;
    randn_tensor(dst->b, 0, 1);
  }
}

void InitTanhModule(TanhModule *dst) { ; }

void InitSoftmaxModule(SoftmaxModule *dst, int axis) { dst->axis = axis; }

void InitMSEModule(MSELossModule *dst) { ; }
void InitCrossEntropyModule(CrossEntropyModule *dst) { ; }
