#include "aux_tensor.h"
#include <aux_tensor_ops.h>
#include <helpers.h>
#include <modules.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor.h>

struct LinearModel {
  LinearModule lm;
};

struct LinearTrainer {
  LinearModule lm;
  MSELossModule mse;

  Tensor **params;
  size_t param_count;

  Tensor *intermidiates;
  size_t intermidiate_count;
};

void Forward(struct LinearTrainer *model, Tensor *input, Tensor *target) {
  LinearForward(model->intermidiates, &model->lm, input);
  MSELossForward(model->intermidiates + 1, &model->mse, model->intermidiates,
                 target);
}

void Backward(struct LinearTrainer *model, Tensor *input, Tensor *target,
              float grad_step) {
  ZeroGrad(input);

  for (int q = 0; q < model->param_count; ++q) {
    ZeroGrad(model->params[q]);
  }
  for (int q = 0; q + 1 < model->intermidiate_count; ++q) {
    ZeroGrad(model->intermidiates + q);
  }

  FillGrad(model->intermidiates + model->intermidiate_count - 1, 1.0);

  MSELossBackward(model->intermidiates + 1, &model->mse, model->intermidiates,
                  target);
  LinearBackward(model->intermidiates, &model->lm, input);

  for (int q = 0; q < model->param_count; ++q) {
    GradUpdate(model->params[q], grad_step);
  }
}

void GenerateLinearModel(Tensor *dst, Tensor *W, Tensor *x, float dev) {
  RefAuxTensor rw;
  RefAuxTensor rx;
  RefAuxTensor rdst;

  REF_AUX_TENSOR(&rw, W);
  REF_AUX_TENSOR(&rx, x);
  REF_AUX_TENSOR(&rdst, dst);

  AffineBroadcastAssign(&rdst, &rx, &rw, NULL);

  Tensor error;
  EmptyLike(&error, dst);
  InitRandTensor(&error, 0, 1);

  RefAuxTensor rerror;
  REF_AUX_TENSOR(&rerror, &error);

  AddSameShape(&rdst, &rerror);
}

// Model of type
//    (2)   (0 1)             (e_1)
//    (3) = (1 0) ((a b)^T) + (e_2)
//    (6)   (1 1)             (e_3)
// Where e_i \sim N(0, 1)

void TrainLinearModel() {
  Tensor X, w;
  Tensor y;
  const size_t samples = 3;
  const size_t features = 2;

  float y_samples[] = {2, 3, 6};
  CreateTensor(&y, 2, (size_t[]){samples, 1}, y_samples);

  float x_samples[] = {0, 1, 1, 0, 1, 1};
  CreateTensor(&X, 2, (size_t[]){samples, features}, x_samples);

  CreateRandTensor(&w, 2, (size_t[]){features, 1}, 0, 0.1);

  struct LinearTrainer lt;

  InitLinearModule(&lt.lm, &X, NULL);
  InitMSEModule(&lt.mse);

  Tensor *params[1] = {&w};
  Tensor intermidiates[2];

  lt.params = params;
  lt.param_count = 1;

  lt.intermidiates = intermidiates;
  lt.intermidiate_count = 2;

  CreateEmptyTensor(intermidiates, 2, (size_t[]){samples, 1});
  CreateOnes(intermidiates + 1, 2, (size_t[]){1, 1});

  float grad_step = 0.01;
  for (int epoch = 0; epoch <= 300; ++epoch) {
    Forward(&lt, &w, &y);

    if (epoch % 10 == 0) {
      printf("epoch = %i, Loss = %f\n", epoch, Item(intermidiates + 1));
      printf("%f, %f\n", w.data[0], w.data[1]);
    }

    Backward(&lt, &w, &y, grad_step);
  }

  FreeTensor(&y);
  FreeTensor(&X);
  FreeTensor(&w);
  for (int i = 0; i < 2; ++i) {
    FreeTensor(intermidiates + i);
  }
}

int main() {
  TrainLinearModel();
  return 0;
}
