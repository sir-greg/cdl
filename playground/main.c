#include <math.h>
#include <tensor.h>

void Tanh(Tensor *dst, Tensor *input) {
  CreateEmptyTensor(input->view, dst);
  for (size_t i = 0; i < input->view[0]; ++i) {
    for (size_t j = 0; j < input->view[1]; ++j) {
      *elementOf(dst, i, j) = tanh(*elementOf(input, i, j));
    }
  }
}

void Sum(Tensor *dst, Tensor *input, int axis) {
  if (axis == 1) {
    CreateEmptyColumn(input->view[0], dst);
    for (size_t i = 0; i < input->view[0]; ++i) {
      *elementOf(dst, i, 0) = 0;
      for (size_t j = 0; j < input->view[1]; ++j) {
        *elementOf(dst, i, 0) += *elementOf(input, i, j);
      }
    }
  } else {
    CreateEmptyRow(input->view[1], dst);
    for (size_t j = 0; j < input->view[1]; ++j) {
      *elementOf(dst, 0, j) = 0;
      for (size_t i = 0; i < input->view[0]; ++i) {
        *elementOf(dst, 0, j) += *elementOf(input, i, j);
      }
    }
  }
}

void Mean(Tensor *dst, Tensor *input, int axis) {
  Sum(dst, input, axis);
  InPlaceMultiplyScalar(dst, 1.0 / input->view[axis]);
}

// W @ input + b
void AffineInPlace(Tensor* dst, Tensor *input, Tensor *W, Tensor *b) {
  InPlaceMultiply(W, input, dst);
  InPlaceAdditionBroadcast(dst, b);
}

// W @ input + b
void Affine(Tensor *dst, Tensor *input, Tensor *W, Tensor *b) {
  CreateEmptyTensor((unsigned[]){W->view[0], input->view[1]}, dst);
  InPlaceMultiply(W, input, dst);
  InPlaceAdditionBroadcast(dst, b);
}

void ReLU(Tensor *output, Tensor *input) {
  EmptyLike(output, input);
  for (int i = 0; i < LenofTensor(input); ++i) {
    output->data[i] = (input->data[i] > 0) ? input->data[i] : 0;
  }
}

int main() {
  Tensor c, W, b, output;
  CreateTensor((int[]){2, 2}, (float[]){-2, 3, 4, 5}, &c);
  CreateTensor((int[]){2, 2}, (float[]){0.5, 0.5, 1, 1}, &W);
  CreateTensor((int[]){1, 2}, (float[]){3, 4}, &b);

  ReLU(&output, &c);
  print(&output);

  FreeTensor(&c);
  FreeTensor(&W);
  FreeTensor(&b);
  FreeTensor(&output);
}
