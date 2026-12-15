#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct Dataset {
  void (*GetSample)(struct Dataset *);
  size_t (*DatasetLen)(struct Dataset *);
} Dataset;

typedef struct Dataloader {
  size_t batch_size;
  Dataset *dataset;
} Dataloader;

typedef struct MnistDataset {
  Dataset dataset;
} MnistDataset;

typedef enum IDXType {
  UBYTE = 0x08,
  SBYTE,
  SHORT = 0x0B,
  INT,
  FLOAT,
  DOUBLE
} IDXType;

typedef struct IDXdata {
  IDXType type;
  uint8_t dim_count;
  uint32_t *dims;
  char *data;
} IDXdata;

void PrintIDXdata(IDXdata* data);
void FreeIDXdata(IDXdata* data);

int ReadIDX(const char *path, IDXdata *);
