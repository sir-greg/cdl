#include <modules.h>
#include <stdlib.h>

Tensor *LinearForwardFunc(Module *module, Tensor *input) {
  LinearModule *lm = (LinearModule *)module;
  Tensor *result = (Tensor *)malloc(sizeof(Tensor));
  InitFromAffine(result, lm->W, input, lm->b);
  return result;
}

void InitLinearModule(Tensor *W, Tensor *b, Module *module) {
  LinearModule *linear_module = (LinearModule *)malloc(sizeof(LinearModule));
  linear_module->W = W;
  linear_module->b = b;
  module = (Module *)linear_module;
  module->forward = LinearForwardFunc;
  module->backward = AffineBackward;
}

void InitLinearModuleRand(Module *module, bool has_bias) {
  LinearModule *linear_module = (LinearModule *)malloc(sizeof(LinearModule));
  linear_module->W = (Tensor*)malloc(sizeof(Tensor));
  linear_module->b = NULL;
  module = (Module *)linear_module;
  module->forward = LinearForwardFunc;
  module->backward = AffineBackward;
}
