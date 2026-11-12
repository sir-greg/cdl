#include "tensor_basic.h"
#include <aux_tensor.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

float *elementOf(AuxTensor *tensor, unsigned i, unsigned j) {
  return tensor->data + i * tensor->stride[0] + j * tensor->stride[1];
}

void Zerofy(AuxTensor *tensor) {
  memset(tensor->data, 0, SizeofAuxTensor(tensor));
}

unsigned SizeofAuxTensor(AuxTensor *tensor) {
  return tensor->shape[0] * tensor->shape[1] * sizeof(float);
}

void _print(AuxTensor *tensor) {
  fprintf(stdout, "[\n");
  for (size_t i = 0; i < tensor->shape[0]; ++i) {
    fprintf(stdout, "[");
    for (size_t j = 0; j < tensor->shape[1]; ++j) {
      fprintf(stdout, "%.9f", *elementOf(tensor, i, j));
      if (j + 1 != tensor->shape[1]) {
        fprintf(stdout, ", ");
      }
    }
    fprintf(stdout, "]\n");
  }
  fprintf(stdout, "]\n");
}

void InPlaceAddition(AuxTensor *dst, AuxTensor *add) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) += *elementOf(add, i, j);
    }
  }
}

void InPlaceSubtraction(AuxTensor *dst, AuxTensor *add) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) -= *elementOf(add, i, j);
    }
  }
}

void InPlaceAdditionBroadcast(AuxTensor *dst, AuxTensor *add) {
  if (add->shape[0] == 1) {
    for (int i = 0; i < dst->shape[0]; ++i) {
      for (int j = 0; j < dst->shape[1]; ++j) {
        *elementOf(dst, i, j) += *elementOf(add, 0, j);
      }
    }

  } else {
    for (int i = 0; i < dst->shape[0]; ++i) {
      for (int j = 0; j < dst->shape[1]; ++j) {
        *elementOf(dst, i, j) += *elementOf(add, i, 0);
      }
    }
  }
}

void InPlaceSubtractionBroadcast(AuxTensor *dst, AuxTensor *add) {
  if (add->shape[0] == 1) {
    for (int i = 0; i < dst->shape[0]; ++i) {
      for (int j = 0; j < dst->shape[1]; ++j) {
        *elementOf(dst, i, j) -= *elementOf(add, 0, j);
      }
    }
  } else {
    for (int i = 0; i < dst->shape[0]; ++i) {
      for (int j = 0; j < dst->shape[1]; ++j) {
        *elementOf(dst, i, j) -= *elementOf(add, i, 0);
      }
    }
  }
}

void InPlacePowerAdd(AuxTensor *dst, AuxTensor *power, AuxTensor *input) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) +=
          powf(*elementOf(input, i, j), *elementOf(power, 0, 0));
    }
  }
}

void InPlacePowerAssign(AuxTensor *dst, AuxTensor *power, AuxTensor *input) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) =
          powf(*elementOf(input, i, j), *elementOf(power, 0, 0));
    }
  }
}

void InPlaceMultiplyAdd(AuxTensor *dst, AuxTensor *firstAuxTensor,
                        AuxTensor *secondAuxTensor) {
  for (int i = 0; i < firstAuxTensor->shape[0]; ++i) {
    for (int j = 0; j < secondAuxTensor->shape[1]; ++j) {
      for (int k = 0; k < firstAuxTensor->shape[1]; ++k) {
        *elementOf(dst, i, j) += *elementOf(firstAuxTensor, i, k) *
                                 *elementOf(secondAuxTensor, k, j);
      }
    }
  }
}

void InPlaceMultiplyAssign(AuxTensor *dst, AuxTensor *firstAuxTensor,
                           AuxTensor *secondAuxTensor) {
  for (int i = 0; i < firstAuxTensor->shape[0]; ++i) {
    for (int j = 0; j < secondAuxTensor->shape[1]; ++j) {
      *elementOf(dst, i, j) = 0;
      for (int k = 0; k < firstAuxTensor->shape[1]; ++k) {
        *elementOf(dst, i, j) += *elementOf(firstAuxTensor, i, k) *
                                 *elementOf(secondAuxTensor, k, j);
      }
    }
  }
}

void InPlaceMultiplyScalar(AuxTensor *dst, AuxTensor *mul) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) *= *elementOf(mul, 0, 0);
    }
  }
}

void InPlaceSum(AuxTensor *dst, AuxTensor *src, int axis) {
  if (axis == 1) {
    for (size_t i = 0; i < src->shape[0]; ++i) {
      for (size_t j = 0; j < src->shape[1]; ++j) {
        *elementOf(dst, i, 0) += *elementOf(src, i, j);
      }
    }
  } else {
    for (size_t j = 0; j < src->shape[1]; ++j) {
      for (size_t i = 0; i < src->shape[0]; ++i) {
        *elementOf(dst, 0, j) += *elementOf(src, i, j);
      }
    }
  }
}

void InPlaceReLU(AuxTensor *dst, AuxTensor *src) {
  for (int i = 0; i < dst->shape[0]; ++i) {
    for (int j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) +=
          (*elementOf(src, i, j) > 0) ? *elementOf(src, i, j) : 0;
    }
  }
}

void InPlaceSoftmax(AuxTensor *dst, AuxTensor *src, int axis) {
  if (axis == 0) {
    for (int j = 0; j < src->shape[1]; ++j) {
      float mx = *elementOf(src, 0, j);
      float sm = 0.0;
      for (int i = 1; i < src->shape[0]; ++i) {
        if (mx < *elementOf(src, i, j)) {
          mx = *elementOf(src, i, j);
        }
      }
      for (int i = 0; i < src->shape[0]; ++i) {
        *elementOf(dst, i, j) = expf(*elementOf(src, i, j) - mx);
        sm += *elementOf(dst, i, j);
      }
      for (int i = 0; i < src->shape[0]; ++i) {
        *elementOf(dst, i, j) /= sm;
      }
    }
  } else if (axis == 1) {
    for (int i = 0; i < src->shape[0]; ++i) {
      float mx = *elementOf(src, i, 0);
      float sm = 0.0;
      for (int j = 1; j < src->shape[1]; ++j) {
        if (mx < *elementOf(src, i, j)) {
          mx = *elementOf(src, i, j);
        }
      }
      for (int j = 0; j < src->shape[1]; ++j) {
        *elementOf(dst, i, j) = expf(*elementOf(src, i, j) - mx);
        sm += *elementOf(dst, i, j);
      }
      for (int j = 0; j < src->shape[1]; ++j) {
        *elementOf(dst, i, j) /= sm;
      }
    }
  }
}

void InPlaceAllocateSlice(AuxTensor *dst, unsigned int *shape,
                          unsigned int *start, AuxTensor *src) {
  for (int i = 0; i < shape[0]; ++i) {
    for (int j = 0; j < shape[1]; ++j) {
      *elementOf(dst, i, j) += *elementOf(src, i + start[0], j + start[1]);
    }
  }
}

void AssignTensor(AuxTensor *dst, AuxTensor *src) {
  for (unsigned i = 0; i < dst->shape[0]; ++i) {
    for (unsigned j = 0; j < dst->shape[1]; ++j) {
      *elementOf(dst, i, j) = *elementOf(src, i, j);
    }
  }
}
