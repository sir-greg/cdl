#include <dataset.h>
#include <endian.h>
#include <stdio.h>
#include <stdlib.h>

int ReadIDX(const char *path, struct IDXdata *data) {
  FILE *fp = fopen(path, "r");
  if (fseek(fp, 2, SEEK_CUR) == -1) {
    return -1;
  }
  if (fread(&data->type, 1, 1, fp) != 1) {
    return -1;
  }
  if (fread(&data->dim_count, 1, 1, fp) != 1) {
    return -1;
  }
  data->dims = malloc(sizeof(uint32_t) * data->dim_count);
  size_t total_size = 1;
  for (int i = 0; i < data->dim_count; ++i) {
    if (fread(data->dims + i, 4, 1, fp) != 1) {
      free(data->dims);
      return -1;
    }
    data->dims[i] = be32toh(data->dims[i]);
    total_size *= data->dims[i];
  }
  size_t elem_size = 0;
  switch (data->type) {
  case UBYTE:
  case SBYTE:
    elem_size = 1;
    break;
  case SHORT:
    elem_size = 2;
    break;
  case INT:
  case FLOAT:
    elem_size = 4;
    break;
  case DOUBLE:
    elem_size = 8;
    break;
  }
  data->data = malloc(total_size * elem_size);
  if (fread(data->data, elem_size, total_size, fp) < total_size) {
    free(data->data);
    free(data->dims);
    return -1;
  }
  if (fclose(fp) == EOF) {
    free(data->data);
    free(data->dims);
    return -1;
  }
  return 0;
}

int ReadMNIST(const char *images_path, const char *labels_path,
              struct Dataset *dataset) {
  IDXdata idx_images;
  IDXdata idx_labels;
  if (ReadIDX(images_path, &idx_images) == -1) {
    return -1;
  }

  if (ReadIDX(labels_path, &idx_labels) == -1) {
    return -1;
  }

}
