#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#define TEST_ASSERT(expr, ...)                                                 \
  do {                                                                         \
    if (!(expr)) {                                                             \
      fprintf(stderr, "TEST FAILED %s:%d: \n", __FILE__, __LINE__);            \
      fprintf(stderr, __VA_ARGS__);                                            \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0);

bool fequal(float a, float b, float error) { return fabsf(a - b) < error; }
