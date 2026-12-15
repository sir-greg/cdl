#pragma once
#include <stddef.h>
#include <tensor.h>

struct Module;

// typedef void (*backward_module_fn)(struct Module *, Tensor *, Tensor *);
// typedef void (*forward_fn)(Tensor *, struct Module *, Tensor *);
// typedef void (*get_params_fn)(struct Module *, Tensor **, size_t *);

// typedef struct Module {
//   forward_fn forward;
//   backward_module_fn backward;
//   get_params_fn get_params;
// } Module;

typedef struct LinearModule {
  Tensor *W;
  Tensor *b;
} LinearModule;

typedef struct TanhModule {
} TanhModule;

typedef struct SoftmaxModule {
  int axis;
} SoftmaxModule;

// typedef struct SequentialNonAllocModule {
//   Module module;
//   Module **module_list;  // null-terminated
//   Tensor *intermidiates; // null-terminated
//   size_t module_count;
// } SequentialNonAllocModule;

typedef struct MSELossModule {
} MSELossModule;

typedef struct CrossEntropyModule {
} CrossEntropyModule;

void LinearForward(Tensor *dst, LinearModule *module, Tensor *input);
void TanhForward(Tensor *dst, TanhModule *module, Tensor *input);
void SoftmaxForward(Tensor *dst, SoftmaxModule *module, Tensor *input);
// void SequentialNonAllocForward(Tensor *dst, Module *module, Tensor
// *input);
void MSELossForward(Tensor *dst, MSELossModule *module, Tensor *input,
                    Tensor *target);
void CrossEntropyForward(Tensor *dst, CrossEntropyModule *module, Tensor *input,
                         Tensor *target);

// void LinearGetParams(Module *module, Tensor **param_list, size_t *count);
// void SequentialNonAllocGetParams(Module *module, Tensor **param_list,
//                                  size_t *count);

void LinearBackward(Tensor *dst, LinearModule *module, Tensor *input);
void TanhBackward(Tensor *dst, TanhModule *module, Tensor *input);
void SoftmaxBackward(Tensor *dst, SoftmaxModule *module, Tensor *input);
void MSELossBackward(Tensor *dst, MSELossModule *module, Tensor *input,
                     Tensor *target);
void CrossEntropyBackward(Tensor *dst, CrossEntropyModule *module,
                          Tensor *input, Tensor *target);
// void SequentialNonAllocBackward(Module *module, Tensor *input,
//                                     Tensor *output);

void InitLinearModule(LinearModule *dst, Tensor *W, Tensor *b);
void InitLinearModuleRandn(LinearModule *dst, Tensor *W, Tensor *b);
void InitTanhModule(TanhModule *dst);
void InitSoftmaxModule(SoftmaxModule *dst, int axis);
// void InitSequentialNonAllocModule(Module *dst, Module **module_list,
//                                   Tensor *intermidiates, size_t
//                                   module_count);

// allocates data for AuxTensor diff_aux_tensor on heap, cause needs it.
void InitMSEModule(MSELossModule *dst);
void InitCrossEntropyModule(CrossEntropyModule *dst);

void AllocateLinearModuleRandn(LinearModule *dst, Tensor *W, Tensor *b);
