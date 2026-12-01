#include <backward_pass.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// int _compareTensorPointers(const void *first, const void *second) {
//   if (*(const Tensor **)first < *(const Tensor **)second) {
//     return -1;
//   } else if (*(const Tensor **)first > *(const Tensor **)second) {
//     return 1;
//   }
//   return 0;
// }
// 
// void _dfs_comp_top_sort(Tensor *t, Tensor **topsort, Tensor **sorted_tensors,
//                         bool *marked, unsigned count_tensors, unsigned *pos) {
//   if (!t) {
//     return;
//   }
// 
//   Tensor **it = (Tensor **)bsearch(&t, sorted_tensors, count_tensors,
//                                    sizeof(Tensor *), _compareTensorPointers);
//   if (it == NULL) {
//     fprintf(stderr, "This tensor doesn't belong in graph");
//     exit(1);
//   }
//   if (marked[it - sorted_tensors]) {
//     return;
//   }
//   marked[it - sorted_tensors] = true;
//   Tensor **child = (Tensor **)t->backward_args;
//   if (child) {
//     while (*child) {
//       _dfs_comp_top_sort(*child, topsort, sorted_tensors, marked, count_tensors,
//                          pos);
//       ++child;
//     }
//   }
//   topsort[*pos] = t;
//   ++*pos;
// }
// 
// void ZeroGradTensors(Tensor **all_tensors) {
//   for (Tensor **t = all_tensors; *t; ++t) {
//     ZeroGrad(*t);
//   }
// }
// 
// Tensor **Backward(Tensor *tensor, Tensor **rev_topsort, Tensor **all_tensors) {
//   if (!rev_topsort) {
//     unsigned sz = 0;
//     {
//       Tensor **child = all_tensors;
//       while (*child) {
//         ++sz;
//         ++child;
//       }
//     }
//     qsort(all_tensors, sz, sizeof(Tensor *), _compareTensorPointers);
//     rev_topsort = (Tensor **)malloc((sz + 1) * sizeof(Tensor *));
// 
//     bool *marked = (bool *)malloc(sz * sizeof(bool));
//     memset(marked, 0, sz * sizeof(bool));
// 
//     unsigned pos = 0;
//     _dfs_comp_top_sort(tensor, rev_topsort, all_tensors, marked, sz, &pos);
//     free(marked);
// 
//     for (int i = 0; i < pos / 2; ++i) {
//       Tensor *tmp = rev_topsort[i];
//       rev_topsort[i] = rev_topsort[pos - i - 1];
//       rev_topsort[pos - i - 1] = tmp;
//     }
// 
//     rev_topsort[pos] = NULL;
//   }
// 
//   FillGrad(tensor, 1.0);
//   for (Tensor **t = rev_topsort; *t; ++t) {
//     if ((*t)->backward) {
//       (*t)->backward(*t);
//     }
//   }
// 
//   return rev_topsort;
// }
