#pragma once

#include <tensor.h>

void ZeroGradTensors(Tensor **all_tensors);
Tensor** Backward(Tensor *tensor, Tensor **rev_topsort, Tensor **all_tensors);
