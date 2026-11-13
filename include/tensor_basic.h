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
void print(Tensor *tensor);

void CreateRow(int length, float *data, Tensor *dst);
void CreateColumn(int length, float *data, Tensor *dst);
void CreateTensor(unsigned shape[2], float *data, Tensor *dst);
void RefTensor(Tensor *dst, Tensor *src);

void CreateEmptyRow(int length, Tensor *dst);
void CreateEmptyColumn(int length, Tensor *dst);
void CreateEmptyTensor(unsigned shape[2], Tensor *dst);

void CreateZeros(unsigned shape[2], Tensor *dst);
void CreateOnes(unsigned shape[2], Tensor *dst);

void EmptyLike(Tensor *dst, Tensor *src);
void ChangeView(Tensor *tensor, unsigned shape[2]);
void ChangeViewAndStride(Tensor *tensor, unsigned shape[2], unsigned stride[2]);

void InitFromChangeView(Tensor *dst, Tensor *tensor, unsigned shape[2]);
void InitFromChangeViewAndStride(Tensor *dst, Tensor *tensor, unsigned shape[2],
                                 unsigned stride[2]);

void AllocateSlice(Tensor *dst, unsigned shape[2], unsigned start[2],
                   Tensor *src);

float Item(Tensor *tensor);
void ZeroGrad(Tensor *tensor);
void FillGrad(Tensor *tensor, float value);
