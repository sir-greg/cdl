#pragma once

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Tensor {
  float *data;
  float *grad;
  unsigned view[2];
  unsigned stride[2];
  bool no_grad;
} Tensor;

float *elementOf(Tensor *tensor, unsigned i, unsigned j);
void shapeOf(Tensor* tensor, unsigned view[2]);
void strideOf(Tensor* tensor, unsigned stride[2]);

void print(Tensor *tensor);
unsigned LenofTensor(Tensor *tensor);
unsigned SizeofTensor(Tensor *tensor);
void FreeTensor(Tensor *tensor);

void InitFromTensor(Tensor *dst, Tensor *src);
void EmptyLike(Tensor* dst, Tensor* src);
void CopyTensor(Tensor *dst, Tensor *src);
void RefTensor(Tensor *ref, Tensor *src);
void ChangeView(Tensor *tensor, unsigned view[2]);
void ChangeViewAndStride(Tensor *tensor, unsigned view[2], unsigned stride[2]);

void InPlaceAddition(Tensor *dst, Tensor *add);
void InPlaceSubtraction(Tensor *dst, Tensor *add);
void InPlaceMultiplyScalar(Tensor *dst, float mul);

void InPlaceAdditionBroadcast(Tensor *dst, Tensor *add);
void InPlaceSubtractionBroadCast(Tensor *dst, Tensor *add);

void Transpose(Tensor *dst);
void InPlaceMultiply(Tensor *firstTensor, Tensor *secondTensor, Tensor *result);

void CreateRow(int length, float *data, Tensor *dst);
void CreateColumn(int length, float *data, Tensor *dst);
void CreateTensor(unsigned view[2], float* data , Tensor* dst);

void CreateEmptyRow(int length, Tensor *dst);
void CreateEmptyColumn(int length, Tensor *dst);
void CreateEmptyTensor(unsigned view[2], Tensor *tensor);
