#include <aux_tensor_helpers.h>

void BroadcastWalkBinary(size_t dim, size_t *index, RefAuxTensor *dst_iter,
                         RefAuxTensor *first_iter, RefAuxTensor *second_iter) {
  int j = (int)MAX_TENSOR_DIMENSION - 1 - dim;
  while (j >= 0 && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    if (first_iter->shape[j] != 1) {
      first_iter->data -= first_iter->stride[j] * index[j];
    }
    if (second_iter->shape[j] != 1) {
      second_iter->data -= second_iter->stride[j] * index[j];
    }
    index[j] = 0;
    --j;
  }
  ++index[j];
  dst_iter->data += dst_iter->stride[j];
  if (first_iter->shape[j] != 1) {
    first_iter->data += first_iter->stride[j];
  }
  if (second_iter->shape[j] != 1) {
    second_iter->data += second_iter->stride[j];
  }
}

void BroadcastWalkRegular(size_t dim, size_t *index, RefAuxTensor *dst_iter,
                          RefAuxTensor *other_iter) {
  int j = (int)MAX_TENSOR_DIMENSION - 1 - dim;
  while (j >= 0 && index[j] + 1 == dst_iter->shape[j]) {
    dst_iter->data -= dst_iter->stride[j] * index[j];
    if (other_iter->shape[j] != 1) {
      other_iter->data -= other_iter->stride[j] * index[j];
    }
    index[j] = 0;
    --j;
  }
  ++index[j];
  dst_iter->data += dst_iter->stride[j];
  if (other_iter->shape[j] != 1) {
    other_iter->data += other_iter->stride[j];
  }
}

void AxisWalkRegular(size_t *index, RefAuxTensor **iters, size_t axis) {
  int j = MAX_TENSOR_DIMENSION - 1;
  while (j > axis && index[j] + 1 == iters[0]->shape[j]) {
    for (RefAuxTensor **it = iters; *it; ++it) {
      (*it)->data -= (*it)->stride[j] * index[j];
    }
    index[j] = 0;
    --j;
  }
  if (j == axis) {
    --j;
    while (j >= 0 && index[j] + 1 == iters[0]->shape[j]) {
      for (RefAuxTensor **it = iters; *it; ++it) {
        (*it)->data -= (*it)->stride[j] * index[j];
      }
      index[j] = 0;
      --j;
    }
  }
  ++index[j];
  for (RefAuxTensor **it = iters; *it; ++it) {
    (*it)->data += (*it)->stride[j];
  }
}
