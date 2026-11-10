#pragma once
#include <stddef.h>

typedef struct Dataset {
  void (*GetSample)(struct Dataset *);
  size_t (*DatasetLen)(struct Dataset *);
} Dataset;

typedef struct Dataloader {
  size_t batch_size;
  Dataset *dataset;
} Dataloader;

