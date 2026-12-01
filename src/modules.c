#include <aux_tensor.h>
#include <aux_tensor_ops.h>
#include <modules.h>
#include <rand.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

// int _compareTensorPointers(const void *first, const void *second) {
//   if (*(const Tensor **)first < *(const Tensor **)second) {
//     return -1;
//   } else if (*(const Tensor **)first > *(const Tensor **)second) {
//     return 1;
//   }
//   return 0;
// }

// void _dfs_comp_top_sort(Tensor *t, Tensor **topsort, Tensor **sorted_tensors,
//                         bool *marked, size_t count_tensors, size_t *pos)
//                         {
//   if (!t) {
//     return;
//   }
//
//   Tensor **it = (Tensor **)bsearch(&t, sorted_tensors, count_tensors,
//                                    sizeof(Tensor *), _compareTensorPointers);
//   if (it == NULL) {
//     fprintf(stderr, "This tensor doesn't belong in graph");
//     exit(1);
//   }
//   if (marked[it - sorted_tensors]) {
//     return;
//   }
//   marked[it - sorted_tensors] = true;
//   Tensor **child = (Tensor **)t->backward_args;
//   if (child) {
//     while (*child) {
//       _dfs_comp_top_sort(*child, topsort, sorted_tensors, marked,
//       count_tensors,
//                          pos);
//       ++child;
//     }
//   }
//   topsort[*pos] = t;
//   ++*pos;
// }

void ZeroGradTensors(Tensor **all_tensors) {
  for (Tensor **t = all_tensors; *t; ++t) {
    ZeroGrad(*t);
  }
}

// void TopologicalSort(Tensor *head, Tensor **tensor_list, size_t sz) {
//   qsort(tensor_list, sz, sizeof(Tensor *), _compareTensorPointers);
//   Tensor **rev_topsort = (Tensor **)malloc((sz + 1) * sizeof(Tensor *));
//
//   bool *marked = (bool *)malloc(sz * sizeof(bool));
//   memset(marked, 0, sz * sizeof(bool));
//
//   size_t pos = 0;
//   _dfs_comp_top_sort(head, rev_topsort, tensor_list, marked, sz, &pos);
//   free(marked);
//
//   for (int i = 0; i < pos / 2; ++i) {
//     Tensor *tmp = rev_topsort[i];
//     rev_topsort[i] = rev_topsort[pos - i - 1];
//     rev_topsort[pos - i - 1] = tmp;
//   }
//
//   rev_topsort[pos] = NULL;
//
//   // We expect that head can reach ALL tensors!
//   if (pos == sz) {
//     fprintf(stderr,
//             "Not all tensors are reachable: (reachable = %i) != (all = %zu)",
//             pos, sz);
//   }
//   memcpy(tensor_list, rev_topsort, sizeof(Tensor *) * (pos + 1));
//   free(rev_topsort);
// }

void LinearForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  LinearModule *lm = (LinearModule *)module;
  RefAuxTensor dst_data;
  RefAuxTensor input_data;
  RefAuxTensor w_data;
  RefAuxTensor b_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);
  REF_AUX_TENSOR(&w_data, lm->W);
  if (lm->b == NULL) {
    AffineBroadcastAssign(&dst_data, &input_data, &w_data, NULL);
  } else {
    REF_AUX_TENSOR(&b_data, lm->b);
    AffineBroadcastAssign(&dst_data, &input_data, &w_data, &b_data);
  }
}

void TanhForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  TanhModule *tm = (TanhModule *)module;
  RefAuxTensor dst_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);

  TanhAssign(&dst_data, &input_data);
}

void SoftmaxForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  SoftmaxModule *sm = (SoftmaxModule *)module;
  RefAuxTensor dst_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&input_data, input);

  SoftmaxAxis(&dst_data, &input_data, sm->axis);
}

void SequentialNonAllocForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  SequentialNonAllocModule *seq_m = (SequentialNonAllocModule *)module;
  Module **cur_module = seq_m->module_list;
  Tensor *output = seq_m->intermidiates;
  for (int i = 0; i < seq_m->module_count; ++i) {
    (*(cur_module + i))
        ->forward(seq_m->intermidiates + i, *(cur_module + i), input);
    input = seq_m->intermidiates + i;
  }
  // dst unused, because it is supposed to be the last seq_m->intermidiates
}

void MSELossForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  MSELossModule *mloss = (MSELossModule *)module;
  Tensor *target = mloss->target;

  RefAuxTensor dst_data;
  RefAuxTensor target_data;
  RefAuxTensor input_data;

  REF_AUX_TENSOR(&dst_data, dst);
  REF_AUX_TENSOR(&target_data, target);
  REF_AUX_TENSOR(&input_data, input);

  MSESameShapeAssign(&dst_data, &input_data, &target_data);
}

void LinearGetParams(Module *module, Tensor **param_list, size_t *count) {
  if (!param_list) {
    *count += 2;
  } else {
    param_list[*count] = ((LinearModule *)module)->W;
    *count += 1;
    param_list[*count] = ((LinearModule *)module)->b;
    *count += 1;
  }
}

void SequentialNonAllocGetParams(Module *module, Tensor **param_list,
                                 size_t *count) {
  SequentialNonAllocModule *seq_m = (SequentialNonAllocModule *)module;
  for (int i = 0; i < seq_m->module_count; ++i) {
    Module *m = *(seq_m->module_list + i);
    if (m->get_params)
      m->get_params(m, NULL, count);
  }
}

void LinearBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  LinearModule *lm = (LinearModule *)module;

  Tensor *W = lm->W;
  Tensor *b = lm->b;

  RefAuxTensor grad_input;
  REF_GRAD_AUX_TENSOR(&grad_input, input);

  AuxTensor _data_w_t;
  INIT_VIEW_OF_TENSOR_T(&_data_w_t, W, MAX_TENSOR_DIMENSION - 2,
                        MAX_TENSOR_DIMENSION - 1);

  RefAuxTensor data_w_t;
  REF_AUX_TENSOR(&data_w_t, &_data_w_t);

  RefAuxTensor grad_output;
  REF_GRAD_AUX_TENSOR(&grad_output, output);

  AuxTensor _data_input_t;
  INIT_VIEW_OF_TENSOR_T(&_data_input_t, input, MAX_TENSOR_DIMENSION - 2,
                        MAX_TENSOR_DIMENSION - 1);

  RefAuxTensor data_input_t;
  REF_AUX_TENSOR(&data_input_t, &_data_input_t);

  RefAuxTensor grad_w;
  REF_GRAD_AUX_TENSOR(&grad_w, W);

  RefAuxTensor grad_b;
  REF_GRAD_AUX_TENSOR(&grad_b, b);

  MultiplyBroadcastAdd(&grad_input, &data_w_t, &grad_output);

  MultiplyBroadcastAdd(&grad_w, &grad_output, &data_input_t);
  if (b) {
    AddBroadcast(&grad_b, &grad_output);
  }
}

void TanhBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  const size_t length = LenofTensor(input);
  for (size_t i = 0; i < length; ++i) {
    input->grad[i] += (1 - output->data[i] * output->data[i]) * output->grad[i];
  }
}

static inline void _softmax_op1(RefAuxTensor *grad_input,
                                RefAuxTensor *data_output,
                                RefAuxTensor *grad_output) {
  *grad
}

void SoftmaxBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  SoftmaxModule *sm = (SoftmaxModule *)module;

  int axis = sm->axis;

  RefAuxTensor grad_input;
  REF_GRAD_AUX_TENSOR(&grad_input, input);

  RefAuxTensor grad_output;
  REF_GRAD_AUX_TENSOR(&grad_output, output);

  RefAuxTensor data_output;
  REF_AUX_TENSOR(&data_output, output);

  AddBroadcast(&grad_input, );

  if (axis == 0) {
    for (int j = 0; j < input->shape[1]; ++j) {
      float mult = 0.0;
      for (int i = 0; i < input->shape[0]; ++i) {
        mult += *elementOf(VIEW_OF_TENSOR(output), i, j) *
                *elementOf(GRAD_VIEW_OF_TENSOR(output), i, j);
      }
      for (int i = 0; i < input->shape[0]; ++i) {
        *elementOf(GRAD_VIEW_OF_TENSOR(input), i, j) +=
            *elementOf(VIEW_OF_TENSOR(output), i, j) *
            (*elementOf(GRAD_VIEW_OF_TENSOR(output), i, j) - mult);
      }
    }
  } else if (axis == 1) {
    for (int i = 0; i < input->shape[0]; ++i) {
      float mult = 0.0;
      for (int j = 0; j < input->shape[1]; ++j) {
        mult += *elementOf(VIEW_OF_TENSOR(output), i, j) *
                *elementOf(GRAD_VIEW_OF_TENSOR(output), i, j);
      }
      for (int j = 0; j < input->shape[1]; ++j) {
        *elementOf(GRAD_VIEW_OF_TENSOR(input), i, j) +=
            *elementOf(VIEW_OF_TENSOR(output), i, j) *
            (*elementOf(GRAD_VIEW_OF_TENSOR(output), i, j) - mult);
      }
    }
  }
}

void MSELossBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  MSELossModule *mse_module = (MSELossModule *)module;
  Tensor *target = mse_module->target;
  const size_t length = LenofTensor(input);
  for (size_t i = 0; i < length; ++i) {
    input->grad[i] += 2 * (input->data[i] - target->data[i]) * output->grad[0];
  }
}

void SequentialNonAllocBackwardFunc(Module *module, Tensor *input,
                                    Tensor *output) {
  SequentialNonAllocModule *sm = (SequentialNonAllocModule *)module;
  Tensor *cur = output;

  for (size_t k = sm->module_count; k > 1; --k) {
    sm->module_list[k - 1]->backward(sm->module_list[k - 1],
                                     sm->intermidiates + k - 2,
                                     sm->intermidiates + k - 1);
  }
  sm->module_list[0]->backward(sm->module_list[0], input, sm->intermidiates);
}

void InitLinearModule(Module *dst, Tensor *W, Tensor *b) {
  LinearModule *linear_module = (LinearModule *)dst;
  linear_module->W = W;
  linear_module->b = b;
  dst->forward = LinearForwardFunc;
  dst->backward = LinearBackwardFunc;
  dst->get_params = LinearGetParams;
}

void AllocateLinearModuleRandn(Module *dst, Tensor *W, Tensor *b) {
  LinearModule *linear_module = (LinearModule *)dst;
  linear_module->W = W;
  randn_tensor(linear_module->W, 0, 1);

  linear_module->b = b;
  if (b != NULL) {
    randn_tensor(linear_module->b, 0, 1);
  }
  dst->forward = LinearForwardFunc;
  dst->backward = LinearBackwardFunc;
  dst->get_params = LinearGetParams;
}

void InitLinearModuleRandn(Module *dst, Tensor *W, Tensor *b) {
  LinearModule *linear_module = (LinearModule *)dst;

  linear_module->W = W;
  randn_tensor(linear_module->W, 0, 1);

  linear_module->b = b;
  if (b->shape[0] > 0 && b->shape[1] > 0) {
    linear_module->b = b;
    randn_tensor(linear_module->b, 0, 1);
  }

  dst->forward = LinearForwardFunc;
  dst->backward = LinearBackwardFunc;
  dst->get_params = LinearGetParams;
}

void InitTanhModule(Module *dst) {
  TanhModule *tanh_module = (TanhModule *)dst;
  dst->forward = TanhForwardFunc;
  dst->backward = TanhBackwardFunc;
  dst->get_params = NULL; // tanh has no params to train
}

void InitSoftmaxModule(Module *dst, int axis) {
  SoftmaxModule *softmax_module = (SoftmaxModule *)dst;
  softmax_module->axis = axis;
  dst->forward = SoftmaxForwardFunc;
  dst->backward = SoftmaxBackwardFunc;
  dst->get_params = NULL; // softmax has no params to train
}

void InitSequentialNonAllocModule(Module *dst, Module **module_list,
                                  Tensor *intermidiates, size_t module_count) {
  SequentialNonAllocModule *sna_module = (SequentialNonAllocModule *)dst;
  sna_module->module_list = module_list;
  sna_module->intermidiates = intermidiates;
  sna_module->module_count = module_count;
  dst->forward = SequentialNonAllocForwardFunc;
  dst->backward = SequentialNonAllocBackwardFunc;
  dst->get_params = SequentialNonAllocGetParams;
}

void AllocateMSEModule(Module *dst, Tensor *target) {
  MSELossModule *mse_module = (MSELossModule *)dst;
  mse_module->target = target;

  dst->forward = MSELossForwardFunc;
  dst->backward = MSELossBackwardFunc;
  dst->get_params = NULL;
}
