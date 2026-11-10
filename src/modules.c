#include "tensor_basic.h"
#include <modules.h>
#include <rand.h>
#include <stdlib.h>

void LinearForwardFunc(Tensor *dst, Module *module, Tensor *input) {
  LinearModule *lm = (LinearModule *)module;
  Affine(dst, lm->W, input, lm->b);
}

void TanhForwardFunc(Tensor *dst) {
  TanhModule* tm = 
} 

void InitLinearModule(Module *dst, Tensor *W, Tensor *b) {
  LinearModule *linear_module = (LinearModule *)dst;
  linear_module->W = W;
  linear_module->b = b;
  dst->forward = LinearForwardFunc;
  dst->backward = AffineBackward;
}

void InitLinearModuleRand(Module *dst, unsigned w_shape[2],
                          unsigned b_shape[2]) {
  LinearModule *linear_module = (LinearModule *)dst;

  linear_module->W = (Tensor *)malloc(sizeof(Tensor));
  randn_tensor(linear_module->W, w_shape, 0, 1);

  linear_module->b = NULL;
  if (b_shape[0] > 0 && b_shape[1] > 0) {
    randn_tensor(linear_module->b, b_shape, 0, 1);
  }

  dst = (Module *)linear_module;
  dst->forward = LinearForwardFunc;
  dst->backward = AffineBackward;
}

void InitTanhModule(Module *dst) {
  TanhModule *tanh_module = (TanhModule *)dst;
  dst->forward = TanhForwardFunc;
}
