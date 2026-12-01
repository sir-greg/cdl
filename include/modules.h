#pragma once
#include <stddef.h>
#include <tensor.h>

struct Module;

typedef void (*backward_module_fn)(struct Module *, Tensor *, Tensor *);
typedef void (*forward_fn)(Tensor *, struct Module *, Tensor *);
typedef void (*get_params_fn)(struct Module *, Tensor **, size_t *);
typedef void (*destroy_fn)(struct Module *);

typedef struct Module {
  forward_fn forward;
  backward_module_fn backward;
  get_params_fn get_params;
  destroy_fn destroy;
} Module;

typedef struct LinearModule {
  Module module;
  Tensor *W;
  Tensor *b;
} LinearModule;

typedef struct TanhModule {
  Module module;
} TanhModule;

typedef struct SoftmaxModule {
  Module module;
  int axis;
} SoftmaxModule;

typedef struct SequentialNonAllocModule {
  Module module;
  Module **module_list;  // null-terminated
  Tensor *intermidiates; // null-terminated
  size_t module_count;
} SequentialNonAllocModule;

typedef struct MSELossModule {
  Module module;
  Tensor *target;
} MSELossModule;

void LinearForwardFunc(Tensor *dst, Module *module, Tensor *input);
void TanhForwardFunc(Tensor *dst, Module *module, Tensor *input);
void SoftmaxForwardFunc(Tensor *dst, Module *module, Tensor *input);
void SequentialNonAllocForwardFunc(Tensor *dst, Module *module, Tensor *input);
void MSELossForwardFunc(Tensor *dst, Module *module, Tensor *input);

void LinearGetParams(Module *module, Tensor **param_list, size_t *count);
void SequentialNonAllocGetParams(Module *module, Tensor **param_list,
                                 size_t *count);

void LinearBackwardFunc(Module *module, Tensor *input, Tensor *output);
void TanhBackwardFunc(Module *module, Tensor *input, Tensor *output);
void SoftmaxBackwardFunc(Module *module, Tensor *input, Tensor *output);
void MSELossBackwardFunc(Module *module, Tensor *input, Tensor *output);
void SequentialNonAllocBackwardFunc(Module *module, Tensor *input,
                                    Tensor *output);

void InitLinearModule(Module *dst, Tensor *W, Tensor *b);
void InitLinearModuleRandn(Module *dst, Tensor *W, Tensor *b);
void InitTanhModule(Module *dst);
void InitSoftmaxModule(Module *dst, int axis);
void InitSequentialNonAllocModule(Module *dst, Module **module_list,
                                  Tensor *intermidiates, size_t module_count);

// allocates data for AuxTensor diff_aux_tensor on heap, cause needs it.
void AllocateMSEModule(Module *dst, Tensor *target);

void AllocateLinearModuleRandn(Module *dst, Tensor *W, Tensor *b);
