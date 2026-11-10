#pragma once
#include <tensor.h>

struct Module;

typedef void (*forward_fn)(Tensor*, struct Module *, Tensor *);

typedef struct Module {
  forward_fn forward;
  backward_fn backward;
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

typedef struct Sequential {
  Module module;
} Sequential;

void LinearForwardFunc(Tensor* dst, Module* module, Tensor* input);
void InitLinearModule(Module* dst, Tensor* W, Tensor* b);
void InitLinearModuleRand(Module* dst, unsigned w_shape[2], unsigned b_shape[2]);

void InitTanhModule(Module* dst);
