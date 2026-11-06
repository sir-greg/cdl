#include <debug_utils.h>
#include <tensor.h>

float *elementOf(Tensor *tensor, unsigned i, unsigned j) {
  return tensor->data + i * tensor->stride[0] + j * tensor->stride[1];
}

void shapeOf(Tensor *tensor, unsigned view[2]) {
  memcpy(view, tensor->view, 2 * sizeof(unsigned));
}

void strideOf(Tensor *tensor, unsigned stride[2]) {
  memcpy(stride, tensor->stride, 2 * sizeof(unsigned));
}

void print(Tensor *tensor) {
  fprintf(stdout, "[\n");
  for (size_t i = 0; i < tensor->view[0]; ++i) {
    fprintf(stdout, "[");
    for (size_t j = 0; j < tensor->view[1]; ++j) {
      fprintf(stdout, "%.3f", *elementOf(tensor, i, j));
      if (j + 1 != tensor->view[1]) {
        fprintf(stdout, ", ");
      }
    }
    fprintf(stdout, "]\n");
  }
  fprintf(stdout, "]\n");
}

unsigned LenofTensor(Tensor *tensor) {
  return tensor->view[0] * tensor->view[1];
}

unsigned SizeofTensor(Tensor *tensor) {
  return tensor->view[0] * tensor->view[1] * sizeof(float);
}

void FreeTensor(Tensor *tensor) { free(tensor->data); }

void InitFromTensor(Tensor *dst, Tensor *src) {
  dst->data = (float *)malloc(SizeofTensor(src));
  memcpy(dst->data, src->data, SizeofTensor(src));
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);

  dst->grad = src->grad;
  dst->no_grad = src->no_grad;
}

void EmptyLike(Tensor *dst, Tensor *src) {
  dst->data = (float *)malloc(SizeofTensor(src));
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);

  dst->grad = src->grad;
  dst->no_grad = src->no_grad;
}

void CopyTensor(Tensor *dst, Tensor *src) {
  memcpy(dst->data, src->data, SizeofTensor(src));
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);

  dst->grad = src->grad;
  dst->no_grad = src->no_grad;
}

void RefTensor(Tensor *dst, Tensor *src) {
  dst->data = src->data;
  memcpy(dst->view, src->view, sizeof(unsigned) * 2);
  memcpy(dst->stride, src->stride, sizeof(unsigned) * 2);

  dst->grad = src->grad;
  dst->no_grad = src->no_grad;
}

void ChangeView(Tensor *tensor, unsigned view[2]) {
  if (view[0] == -1) {
    view[0] = LenofTensor(tensor) / view[1];
  } else if (view[1] == -1) {
    view[1] = LenofTensor(tensor) / view[0];
  }
  memcpy(tensor->view, view, sizeof(unsigned) * 2);

  tensor->stride[0] = view[1];
  tensor->stride[1] = 1;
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

void InPlaceSubtraction(Tensor *dst, Tensor *add) {
  for (int i = 0; i < LenofTensor(dst); ++i) {
    dst->data[i] -= add->data[i];
  }
}

void InPlaceAdditionBroadcast(Tensor *dst, Tensor *add) {
  unsigned view[2];
  shapeOf(add, view);
  if (view[0] == 1) {
    for (int i = 0; i < dst->view[0]; ++i) {
      for (int j = 0; j < dst->view[1]; ++j) {
        *elementOf(dst, i, j) += *elementOf(add, 0, j);
      }
    }
  } else {
    for (int i = 0; i < dst->view[0]; ++i) {
      for (int j = 0; j < dst->view[1]; ++j) {
        *elementOf(dst, i, j) += *elementOf(add, i, 0);
      }
    }
  }
}

void InPlaceAdditionSubtraction(Tensor *dst, Tensor *add) {
  unsigned view[2];
  shapeOf(add, view);
  if (view[0] == 1) {
    for (int i = 0; i < dst->view[0]; ++i) {
      for (int j = 0; j < dst->view[1]; ++j) {
        *elementOf(dst, i, j) -= *elementOf(add, 0, j);
      }
    }
  } else {
    for (int i = 0; i < dst->view[0]; ++i) {
      for (int j = 0; j < dst->view[1]; ++j) {
        *elementOf(dst, i, j) -= *elementOf(add, i, 0);
      }
    }
  }
}

void Transpose(Tensor *dst) {
  unsigned newView[2] = {dst->view[0], dst->view[1]};
  unsigned newStride[2] = {dst->stride[1], dst->stride[0]};
  ChangeViewAndStride(dst, newView, newStride);
}

void InPlaceMultiply(Tensor *firstTensor, Tensor *secondTensor, Tensor *result) {
  int fr = firstTensor->view[0];
  int fc = firstTensor->view[1];
  int sc = secondTensor->view[1];

  for (int i = 0; i < fr; ++i) {
    for (int j = 0; j < sc; ++j) {
      *elementOf(result, i, j) = 0;
      for (int k = 0; k < fc; ++k) {
        *elementOf(result, i, j) +=
            *elementOf(firstTensor, i, k) * *elementOf(secondTensor, k, j);
      }
    }
  }
}

void InPlaceMultiplyScalar(Tensor *dst, float mul) {
  for (int i = 0; i < LenofTensor(dst); ++i) {
    dst->data[i] *= mul;
  }
}

void CreateEmptyRow(int length, Tensor *dst) {
  CreateEmptyTensor((int[]){1, length}, dst);
}

void CreateEmptyColumn(int length, Tensor *dst) {
  CreateEmptyTensor((int[]){length, 1}, dst);
}

void CreateEmptyTensor(unsigned view[2], Tensor *tensor) {
  tensor->data = (float *)malloc(view[0] * view[1] * sizeof(float));
  memcpy(tensor->view, view, sizeof(unsigned) * 2);
  tensor->stride[0] = view[1];
  tensor->stride[1] = 1;
}

void CreateRow(int length, float *data, Tensor *dst) {
  CreateEmptyRow(length, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

void CreateColumn(int length, float *data, Tensor *dst) {
  CreateEmptyColumn(length, dst);
  memcpy(dst->data, data, sizeof(float) * length);
}

void CreateTensor(unsigned view[2], float *data, Tensor *dst) {
  CreateEmptyTensor(view, dst);
  memcpy(dst->data, data, view[0] * view[1] * sizeof(float));
}
