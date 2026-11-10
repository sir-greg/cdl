#pragma once
#include <tensor.h>

struct Module;

typedef Tensor *(*forward_fn)(struct Module *, Tensor *);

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

void InitLinearModule(Tensor* W, Tensor* b, Module* module);
void InitLinearModuleRand(Module* module, bool has_bias);
