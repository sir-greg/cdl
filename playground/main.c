#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEBUG(msg) fprintf(stdout, msg)

typedef struct Tensor {
  float *data;
  unsigned view[2];
  unsigned stride[2];
} Tensor;

void print(Tensor *tensor) {
  fprintf(stdout, "[");
  for (size_t i = 0; i < tensor->view[0]; ++i) {
    fprintf(stdout, "[");
    for (size_t j = 0; j < tensor->view[1]; ++j) {
      fprintf(stdout, "%.3f",
              tensor[i * tensor->stride[0] + j * tensor->stride[1]]);
      if (j + 1 == tensor->view[1]) {

      }
    }
  }
}

unsigned LenofTensor(Tensor *tensor) {
  return tensor->view[0] * tensor->view[1];
}

unsigned SizeofTensor(Tensor *tensor) {
  return tensor->view[0] * tensor->view[1] * sizeof(float);
}

void CreateEmptyTensor(unsigned view[2], Tensor *tensor) {
  tensor->data = (float *)malloc(view[0] * view[1] * sizeof(float));
  memcpy(tensor->view, view, sizeof(unsigned) * 2);
  tensor->stride[0] = 1;
  tensor->stride[1] = view[0];
}

void FreeTensor(Tensor *tensor) { free(tensor->data); }

void InitFromTensor(Tensor *dst, Tensor *src) {
  dst->data = (float *)malloc(SizeofTensor(src));
  memcpy(dst->data, src->data, SizeofTensor(src));
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);
}

void CopyTensor(Tensor *dst, Tensor *src) {
  memcpy(dst->data, src->data, SizeofTensor(src));
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);
}

void RefTensor(Tensor *ref, Tensor *src) {
  ref->data = src->data;
  memcpy(ref->view, src->view, sizeof(unsigned) * 2);
  memcpy(ref->stride, src->stride, sizeof(unsigned) * 2);
}

void ChangeView(Tensor *tensor, unsigned view[2]) {
  if (view[0] == -1) {
    view[0] = LenofTensor(tensor) / view[1];
  } else if (view[1] == -1) {
    view[1] = LenofTensor(tensor) / view[0];
  }
  memcpy(tensor->view, view, sizeof(unsigned) * 2);

  tensor->stride[0] = 1;
  tensor->stride[1] = view[0];
}

void ChangeViewAndStride(Tensor *tensor, unsigned view[2], unsigned stride[2]) {
  if (view[0] == -1) {
    view[0] = LenofTensor(tensor) / view[1];
  } else if (view[1] == -1) {
    view[1] = LenofTensor(tensor) / view[0];
  }
  memcpy(tensor->view, view, sizeof(unsigned) * 2);
  memcpy(tensor->stride, stride, sizeof(unsigned) * 2);
}

void InPlaceAddition(Tensor *dst, Tensor *add) {
  for (int i = 0; i < LenofTensor(dst); ++i) {
    dst->data[i] += add->data[i];
  }
}

void Transpose(Tensor *dst) {
  unsigned newView[2] = {dst->view[0], dst->view[1]};
  unsigned newStride[2] = {dst->stride[1], dst->stride[0]};
  ChangeViewAndStride(dst, newView, newStride);
}

void InPlaceMultiply(Tensor *firstTensor, Tensor *secondTensor,
                     Tensor *result) {
  int fr = firstTensor->view[0];
  int frs = firstTensor->stride[0];

  int fc = firstTensor->view[1];
  int fcs = firstTensor->stride[1];

  int sc = secondTensor->view[1];
  int scs = secondTensor->stride[1];
  for (int i = 0; i < fr; i += frs) {
    for (int j = 0; j < sc; j += scs) {
      result->data[i + j] = 0;
      for (int k = 0; k < fc; k += fcs) {
        result->data[i + j] +=
            firstTensor->data[i + k] * secondTensor->data[k + j];
      }
    }
  }
}

void CreateRow(int length, float *data, Tensor *dst) {
  CreateEmptyTensor((int[]){1, length}, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

void CreateColumn(int length, float *data, Tensor *dst) {
  CreateEmptyTensor((int[]){length, 1}, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

int main() {
  Tensor a, b, c;
  CreateRow(4, (float[]){1, 1, 1, 1}, &a);
  CreateRow(4, (float[]){1, 1, 1, 1}, &b);
  CreateEmptyTensor((int[]){2, 2}, &c);

  ChangeView(&a, (int[]){2, 2});
  ChangeView(&b, (int[]){2, 2});

  InPlaceMultiply(&a, &b, &c);

  FreeTensor(&a);
  FreeTensor(&b);
  FreeTensor(&c);
}
