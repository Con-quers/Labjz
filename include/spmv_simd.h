#ifndef SPMV_SIMD_H
#define SPMV_SIMD_H

#include "csr_input.h"

/* True only when both the build and the current machine support AVX2. */
bool spmv_avx2_available(void);

/* Convert zero-based columns into nnz caller-owned entries. Discard the
   output on failure. A matrix may have up to 65536 columns in this format. */
bool spmv_pack_indices(const CsrMatrix *a, uint16_t *out);

/* Static OpenMP row scheduling on valid CSR. A non-NULL packed array replaces
   col_ind for this call. Return the actual team size, or 0 on invalid options
   or unsupported SIMD. The AVX2 reduction can change FP32 rounding. */
int spmv_simd(const CsrMatrix *a, const float *x, float *y, int threads,
              bool use_avx2, const uint16_t *packed);

/* Use a plan from spmv_make_cuts for this matrix and exactly this team.
   The same cuts and optional packed columns can be reused for each new x. */
int spmv_avx2_partitioned(const CsrMatrix *a, const float *x, float *y, int threads,
                          const uint16_t *packed, const int *cuts);

#endif
