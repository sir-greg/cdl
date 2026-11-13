#include "aux_tensor.h"
#include "tensor_math.h"
#include <modules.h>
#include <rand.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    fprintf(stderr, "This tensor doesn't belong in graph");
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

void TopologicalSort(Tensor *head, Tensor **tensor_list, size_t sz) {
  qsort(tensor_list, sz, sizeof(Tensor *), _compareTensorPointers);
  Tensor **rev_topsort = (Tensor **)malloc((sz + 1) * sizeof(Tensor *));

  bool *marked = (bool *)malloc(sz * sizeof(bool));
  memset(marked, 0, sz * sizeof(bool));

  unsigned pos = 0;
  _dfs_comp_top_sort(head, rev_topsort, tensor_list, marked, sz, &pos);
  free(marked);

  for (int i = 0; i < pos / 2; ++i) {
    Tensor *tmp = rev_topsort[i];
    rev_topsort[i] = rev_topsort[pos - i - 1];
    rev_topsort[pos - i - 1] = tmp;
  }

  rev_topsort[pos] = NULL;

  // We expect that head can reach ALL tensors!
  if (pos == sz) {
    fprintf(stderr,
            "Not all tensors are reachable: (reachable = %i) != (all = %zu)",
            pos, sz);
  }
  memcpy(tensor_list, rev_topsort, sizeof(Tensor *) * (pos + 1));
  free(rev_topsort);
}

void LinearForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  LinearModule *lm = (LinearModule *)module;
  Affine(dst, lm->W, input, lm->b);
}

void TanhForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  TanhModule *tm = (TanhModule *)module;
  Tanh(dst, input);
}

void SoftmaxForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  SoftmaxModule *sm = (SoftmaxModule *)module;
  Softmax(dst, input, sm->axis);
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
  *elementOf(VIEW_OF_TENSOR(dst), 0, 0) = 0;
  for (int i = 0; i < input->shape[0]; ++i) {
    for (int j = 0; j < input->shape[1]; ++j) {
      float diff = *elementOf(VIEW_OF_TENSOR(input), i, j) -
                   *elementOf(VIEW_OF_TENSOR(target), i, j);
      *elementOf(VIEW_OF_TENSOR(dst), 0, 0) += diff * diff;
    }
  }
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

  InPlaceMultiplyAdd(GRAD_VIEW_OF_TENSOR(input), VIEW_OF_TENSOR_T(W),
                     GRAD_VIEW_OF_TENSOR(output));

  InPlaceMultiplyAdd(GRAD_VIEW_OF_TENSOR(W), GRAD_VIEW_OF_TENSOR(output),
                     VIEW_OF_TENSOR_T(input));
  if (b) {
    InPlaceAddition(GRAD_VIEW_OF_TENSOR(b), GRAD_VIEW_OF_TENSOR(output));
  }
}

void TanhBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  for (unsigned i = 0; i < input->shape[0]; ++i) {
    for (unsigned j = 0; j < input->shape[1]; ++j) {
      *elementOf(GRAD_VIEW_OF_TENSOR(input), i, j) +=
          (1 - *elementOf(VIEW_OF_TENSOR(output), i, j) *
                   *elementOf(VIEW_OF_TENSOR(output), i, j)) *
          *elementOf(GRAD_VIEW_OF_TENSOR(output), i, j);
    }
  }
}
void SoftmaxBackwardFunc(Module *module, Tensor *input, Tensor *output) {
  SoftmaxModule *sm = (SoftmaxModule *)module;

  int axis = sm->axis;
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
  for (unsigned i = 0; i < input->shape[0]; ++i) {
    for (unsigned j = 0; j < input->shape[1]; ++j) {
      *elementOf(GRAD_VIEW_OF_TENSOR(input), i, j) +=
          2 *
          (*elementOf(VIEW_OF_TENSOR(input), i, j) -
           *elementOf(VIEW_OF_TENSOR(target), i, j)) *
          *elementOf(GRAD_VIEW_OF_TENSOR(output), 0, 0);
    }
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
  init_randn_tensor(linear_module->W, linear_module->W->shape, 0, 1);

  linear_module->b = b;
  if (b != NULL) {
    init_randn_tensor(linear_module->b, linear_module->b->shape, 0, 1);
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

  dst = (Module *)linear_module;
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

void InitMSEModule(Module *dst, Tensor *target) {
  MSELossModule *mse_module = (MSELossModule *)dst;
  mse_module->target = target;
  dst->forward = MSELossForwardFunc;
  dst->backward = MSELossBackwardFunc;
  dst->get_params = NULL;
}
