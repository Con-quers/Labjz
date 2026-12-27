#ifndef SPMV_BALANCE_H
#define SPMV_BALANCE_H

#include "csr_input.h"

typedef enum { SPMV_STATIC, SPMV_DYNAMIC, SPMV_NNZ } SpmvSchedule;

/* For valid CSR row offsets, produce p + 1 whole-row boundaries in cuts. */
bool spmv_make_cuts(const int *row_ptr, int rows, int threads, int *cuts);

/* Provide cuts from spmv_make_cuts for NNZ, or a positive chunk for dynamic.
   Pass work=NULL for timing. A separate probe fills work[0..threads-1] with
   the actual number of entries assigned per worker in that invocation. */
int spmv_balanced(const CsrMatrix *a, const float *x, float *y, int threads,
                  SpmvSchedule policy, int chunk, const int *cuts, int *work);

#endif
