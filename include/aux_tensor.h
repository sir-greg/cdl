#pragma once

#include <stdbool.h>

typedef struct AuxTensor {
  float *data;
  unsigned *shape;
  unsigned *stride;
} AuxTensor;

typedef struct InPlaceComputationConfig {
  void* args;
  void (*function)(AuxTensor *dst, void* args);
} InPlaceComputationConfig;

float *elementOf(AuxTensor *tensor, unsigned i, unsigned j);
unsigned SizeofAuxTensor(AuxTensor *tensor);
void Zerofy(AuxTensor *tensor);
void _print(AuxTensor *tensor);

void InPlaceAddition(AuxTensor *dst, AuxTensor *add);
void InPlaceSubtraction(AuxTensor *dst, AuxTensor *add);
void InPlaceMultiplyScalar(AuxTensor *dst, AuxTensor *mul);
void InPlacePowerAssign(AuxTensor *dst, AuxTensor *power, AuxTensor *input);
void InPlacePowerAdd(AuxTensor *dst, AuxTensor *power, AuxTensor *input);
void InPlaceComputation(AuxTensor *dst, InPlaceComputationConfig *config);

void InPlaceAdditionBroadcast(AuxTensor *dst, AuxTensor *add);
void InPlaceSubtractionBroadCast(AuxTensor *dst, AuxTensor *add);

void InPlaceSum(AuxTensor *dst, AuxTensor *src, int axis);

void InPlaceMultiplyAssign(AuxTensor *dst, AuxTensor *firstAuxTensor,
                           AuxTensor *secondAuxTensor);
void InPlaceMultiplyAdd(AuxTensor *dst, AuxTensor *firstAuxTensor,
                        AuxTensor *secondAuxTensor);

void InPlaceAllocateSlice(AuxTensor *dst, unsigned shape[2], unsigned start[2],
                          AuxTensor *src);

void InPlaceReLU(AuxTensor *dst, AuxTensor *src);
void InPlaceSoftmax(AuxTensor *dst, AuxTensor *src, int axis);

void AssignTensor(AuxTensor *dst, AuxTensor *src);
