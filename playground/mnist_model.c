#include "modules.h"
#include "tensor.h"
#include <aux_tensor.h>
#include <dataset.h>
#include <iso646.h>
#include <rand.h>
#include <stdio.h>

#define SAMPLE_COUNT 60000
#define BATCH 64

struct TrainModel {
  LinearModule lm1;
  TanhModule tm1;
  LinearModule lm2;
  TanhModule tm2;
  LinearModule lm3;
  SoftmaxModule sm;
  CrossEntropyModule ce;

  Tensor intermidiates[7];
  size_t inter_count;

  Tensor *params[6];
  size_t param_count;
};

struct CompleteModel {
  LinearModule lm1;
  TanhModule tm1;
  LinearModule lm2;
  TanhModule tm2;
  LinearModule lm3;
  SoftmaxModule sm;

  Tensor intermidiates[6];
  size_t inter_count;
};

void InitTrainModel(struct TrainModel *model, Tensor *W1, Tensor *b1,
                    Tensor *W2, Tensor *b2, Tensor *W3, Tensor *b3,
                    const size_t batch_count) {
  model->inter_count = 7;
  model->param_count = 6;

  InitLinearModule(&model->lm1, W1, b1);
  CreateEmptyTensor(
      model->intermidiates, 3,
      (size_t[]){batch_count, W1->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitTanhModule(&model->tm1);
  CreateEmptyTensor(
      model->intermidiates + 1, 3,
      (size_t[]){batch_count, W1->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitLinearModule(&model->lm2, W2, b2);
  CreateEmptyTensor(
      model->intermidiates + 2, 3,
      (size_t[]){batch_count, W2->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitTanhModule(&model->tm2);
  CreateEmptyTensor(
      model->intermidiates + 3, 3,
      (size_t[]){batch_count, W2->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitLinearModule(&model->lm3, W3, b3);
  CreateEmptyTensor(
      model->intermidiates + 4, 3,
      (size_t[]){batch_count, W3->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitSoftmaxModule(&model->sm, -2);
  CreateEmptyTensor(
      model->intermidiates + 5, 3,
      (size_t[]){batch_count, W3->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitCrossEntropyModule(&model->ce);

  CreateEmptyTensor(model->intermidiates + 6, 0, NULL);

  model->params[0] = W1;
  model->params[1] = b1;
  model->params[2] = W2;
  model->params[3] = b2;
  model->params[4] = W3;
  model->params[5] = b3;
}

void DestroyTrainModel(struct TrainModel *model) {
  for (size_t i = 0; i < model->inter_count; ++i) {
    FreeTensor(model->intermidiates + i);
  }
}

void ForwardTrain(struct TrainModel *model, Tensor *x, Tensor *y) {
  LinearForward(model->intermidiates, &model->lm1, x);

  TanhForward(model->intermidiates + 1, &model->tm1, model->intermidiates);

  LinearForward(model->intermidiates + 2, &model->lm2,
                model->intermidiates + 1);

  TanhForward(model->intermidiates + 3, &model->tm2, model->intermidiates + 2);

  LinearForward(model->intermidiates + 4, &model->lm3,
                model->intermidiates + 3);

  SoftmaxForward(model->intermidiates + 5, &model->sm,
                 model->intermidiates + 4);

  CrossEntropyForward(model->intermidiates + 6, &model->ce,
                      model->intermidiates + 5, y);
}

void BackwardTrain(struct TrainModel *model, Tensor *x, Tensor *y,
                   float grad_step) {
  for (size_t i = 0; i < model->param_count; ++i) {
    ZeroGrad(model->params[i]);
  }
  for (size_t i = 0; i < model->inter_count - 1; ++i) {
    ZeroGrad(model->intermidiates + i);
  }

  ZeroGrad(x);
  ZeroGrad(y);

  FillGrad(model->intermidiates + model->inter_count - 1, 1.0);

  CrossEntropyBackward(model->intermidiates + 6, &model->ce,
                       model->intermidiates + 5, y);

  SoftmaxBackward(model->intermidiates + 5, &model->sm,
                  model->intermidiates + 4);

  LinearBackward(model->intermidiates + 4, &model->lm3,
                 model->intermidiates + 3);

  TanhBackward(model->intermidiates + 3, &model->tm2, model->intermidiates + 2);

  LinearBackward(model->intermidiates + 2, &model->lm2,
                 model->intermidiates + 1);

  TanhBackward(model->intermidiates + 1, &model->tm1, model->intermidiates);

  LinearBackward(model->intermidiates, &model->lm1, x);

  for (size_t i = 0; i < model->param_count; ++i) {
    GradUpdate(model->params[i], grad_step);
  }
}

void InitCompleteModel(struct CompleteModel *model, Tensor *W1, Tensor *b1,
                       Tensor *W2, Tensor *b2, Tensor *W3, Tensor *b3,
                       const size_t sample_count) {
  model->inter_count = 6;

  InitLinearModule(&model->lm1, W1, b1);
  CreateEmptyTensor(
      model->intermidiates, 3,
      (size_t[]){sample_count, W1->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitTanhModule(&model->tm1);
  CreateEmptyTensor(
      model->intermidiates + 1, 3,
      (size_t[]){sample_count, W1->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitLinearModule(&model->lm2, W2, b2);
  CreateEmptyTensor(
      model->intermidiates + 2, 3,
      (size_t[]){sample_count, W2->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitTanhModule(&model->tm2);
  CreateEmptyTensor(
      model->intermidiates + 3, 3,
      (size_t[]){sample_count, W2->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitLinearModule(&model->lm3, W3, b3);
  CreateEmptyTensor(
      model->intermidiates + 4, 3,
      (size_t[]){sample_count, W3->shape[MAX_TENSOR_DIMENSION - 2], 1});

  InitSoftmaxModule(&model->sm, -2);
  CreateEmptyTensor(
      model->intermidiates + 5, 3,
      (size_t[]){sample_count, W3->shape[MAX_TENSOR_DIMENSION - 2], 1});
}

void DestroyCompleteModel(struct CompleteModel *model) {
  for (size_t i = 0; i < model->inter_count; ++i) {
    FreeTensor(model->intermidiates + i);
  }
}

float AccuracyForward(struct CompleteModel *model, Tensor *x, IDXdata *labels) {
  LinearForward(model->intermidiates, &model->lm1, x);

  TanhForward(model->intermidiates + 1, &model->tm1, model->intermidiates);

  LinearForward(model->intermidiates + 2, &model->lm2,
                model->intermidiates + 1);

  TanhForward(model->intermidiates + 3, &model->tm2, model->intermidiates + 2);

  LinearForward(model->intermidiates + 4, &model->lm3,
                model->intermidiates + 3);

  SoftmaxForward(model->intermidiates + 5, &model->sm,
                 model->intermidiates + 4);

  size_t correct = 0;
  for (size_t i = 0;
       i < (model->intermidiates[5].shape[MAX_TENSOR_DIMENSION - 3]); ++i) {
    int mx = 0;
    for (size_t j = 1; j < 10; ++j) {
      if (*BATCH_ELEMENT_PTR(model->intermidiates + 5, i, j, 0) >
          *BATCH_ELEMENT_PTR(model->intermidiates + 5, i, mx, 0)) {
        mx = j;
      }
    }

    if (mx == labels->data[i]) {
      ++correct;
    }
  }
  return correct * 1.0 /
         (model->intermidiates[5].shape[MAX_TENSOR_DIMENSION - 3]);
}

void TrainAndTestMnist() {

  const size_t digits_count = 10;
  const size_t epoch_count = 500;

  const char *test_images = "./dataset/mnist/t10k-images.idx3-ubyte";
  const char *test_labels = "./dataset/mnist/t10k-labels.idx1-ubyte";

  const char *train_images = "./dataset/mnist/train-images.idx3-ubyte";
  const char *train_labels = "./dataset/mnist/train-labels.idx1-ubyte";

  IDXdata idx_images;
  IDXdata idx_labels;

  if (ReadIDX(train_images, &idx_images) == -1) {
    printf("Failed to read train images\n");
    return;
  }

  if (ReadIDX(train_labels, &idx_labels) == -1) {
    printf("Failed to read train labels\n");
    return;
  }

  PrintIDXdata(&idx_images);
  PrintIDXdata(&idx_labels);

  Tensor images;

  const size_t sample_length = 28 * 28;

  size_t order[SAMPLE_COUNT];
  for (size_t i = 0; i < SAMPLE_COUNT; ++i) {
    order[i] = i;
  }

  CreateEmptyTensor(
      &images, 3,
      (size_t[]){SAMPLE_COUNT, idx_images.dims[1], idx_images.dims[2]});
  SqueezeLastDimensions(&images, 2);

  for (size_t i = 0; i < SAMPLE_COUNT * sample_length; ++i) {
    images.data[i] = idx_images.data[i] / 255.0;
  }

  printf("Read all data from IDX\n");

  Tensor soft_labels;
  CreateEmptyTensor(&soft_labels, 3, (size_t[]){SAMPLE_COUNT, digits_count, 1});

  const float kWrongAnswerProb = 0.2;
  const float kRightAnswerProb = 0.8;

  for (size_t i = 0; i < SAMPLE_COUNT; ++i) {
    for (size_t j = 0; j < digits_count; ++j) {
      if (idx_labels.data[i] != j) {
        *BATCH_ELEMENT_PTR(&soft_labels, i, j, 0) = kWrongAnswerProb / 9;
      } else {
        *BATCH_ELEMENT_PTR(&soft_labels, i, j, 0) = kRightAnswerProb;
      }
    }
  }

  Tensor W1, b1;
  Tensor W2, b2;
  Tensor W3, b3;

  const size_t h1 = 256;
  const size_t h2 = 128;

  CreateRandTensor(&W1, 2, (size_t[]){h1, sample_length}, 0, 0.1);
  CreateZeros(&b1, 2, (size_t[]){h1, 1});

  CreateRandTensor(&W2, 2, (size_t[]){h2, h1}, 0, 0.1);
  CreateZeros(&b2, 2, (size_t[]){h2, 1});

  CreateRandTensor(&W3, 2, (size_t[]){digits_count, h2}, 0, 0.1);
  CreateZeros(&b3, 2, (size_t[]){digits_count, 1});

  struct TrainModel train_model;
  struct CompleteModel complete_model;

  InitTrainModel(&train_model, &W1, &b1, &W2, &b2, &W3, &b3, BATCH);
  InitCompleteModel(&complete_model, &W1, &b1, &W2, &b2, &W3, &b3,
                    SAMPLE_COUNT);

  printf("Initialized model\n");

  float grad_step = 10;

  Tensor batch_input;
  Tensor batch_label;

  CreateEmptyTensor(&batch_input, 3, (size_t[]){BATCH, sample_length, 1});
  CreateEmptyTensor(&batch_label, 3, (size_t[]){BATCH, digits_count, 1});

  for (size_t epoch = 0; epoch < epoch_count; ++epoch) {
    permute_array(order, SAMPLE_COUNT);
    printf("epoch %zu:\n", epoch);
    for (size_t updates = 0; updates < SAMPLE_COUNT / BATCH; ++updates) {
      for (size_t j = 0; j < BATCH; ++j) {
        int k = order[j + updates * BATCH];
        memcpy(
            batch_label.data + j * batch_label.stride[MAX_TENSOR_DIMENSION - 3],
            soft_labels.data + k * soft_labels.stride[MAX_TENSOR_DIMENSION - 3],
            digits_count * sizeof(float));
        memcpy(batch_input.data +
                   j * batch_input.stride[MAX_TENSOR_DIMENSION - 3],
               images.data + k * images.stride[MAX_TENSOR_DIMENSION - 3],
               sample_length * sizeof(float));
      }
      ForwardTrain(&train_model, &batch_input, &batch_label);
      if (updates % 100 == 0) {
        printf("update = %zu, Loss = %f\n", updates,
               Item(&train_model.intermidiates[6]));
      }
      BackwardTrain(&train_model, &batch_input, &batch_label, grad_step);
    }
  }

  float accuracy = AccuracyForward(&complete_model, &images, &idx_labels);
  printf("Train Accuracy: %f %%", accuracy * 100);

  FreeTensor(&batch_input);
  FreeTensor(&batch_label);

  FreeTensor(&W1);
  FreeTensor(&b1);

  FreeTensor(&W2);
  FreeTensor(&b2);

  FreeTensor(&W3);
  FreeTensor(&b3);

  FreeTensor(&soft_labels);
  FreeTensor(&images);

  DestroyTrainModel(&train_model);
  DestroyCompleteModel(&complete_model);

  FreeIDXdata(&idx_images);
  FreeIDXdata(&idx_labels);
}

int main() {
  TrainAndTestMnist();
  return 0;
}
