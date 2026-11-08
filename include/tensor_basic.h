#pragma once
#include <stdbool.h>

struct Tensor;

typedef void (*backward_fn)(struct Tensor *);

typedef struct Tensor {
  float *data;
  float *grad;
  unsigned shape[2];
  unsigned stride[2];
  backward_fn backward;
  void *backward_args;
  bool no_grad;
} Tensor;

unsigned LenofTensor(Tensor *tensor);
unsigned SizeofTensor(Tensor *tensor);
void FreeTensor(Tensor *tensor);
void print(Tensor* tensor);

void CreateRow(int length, float *data, Tensor *dst);
void CreateColumn(int length, float *data, Tensor *dst);
void CreateTensor(unsigned view[2], float *data, Tensor *dst);

void CreateEmptyRow(int length, Tensor *dst);
void CreateEmptyColumn(int length, Tensor *dst);
void CreateEmptyTensor(unsigned view[2], Tensor *tensor);

void EmptyLike(Tensor *dst, Tensor *src);
void CopyTensor(Tensor *dst, Tensor *src);
void RefTensor(Tensor *ref, Tensor *src);
void ChangeView(Tensor *tensor, unsigned view[2]);
void ChangeViewAndStride(Tensor *tensor, unsigned view[2], unsigned stride[2]);

float Item(Tensor *tensor);
