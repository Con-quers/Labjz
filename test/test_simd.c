#include "csr_input.h"
#include "sequential.h"
#include "spmv_simd.h"
#include "spmv_balance.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #test); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

enum { ROWS = 72, COLS = 65536, ENTRIES = ROWS * (ROWS - 1) / 2 };

static void check_rows(const CsrMatrix *a, const float *x, const float *y,
                       const float *serial, bool vector)
{
    for (int i = 0; i < a->rows; ++i) {
        double ref = 0.0, scale = 0.0;
        for (int j = a->row_ptr[i]; j < a->row_ptr[i + 1]; ++j) {
            double term = (double)a->values[j] * x[a->col_ind[j]];
            ref += term;
            scale += fabs(term);
        }
        CHECK(isfinite(y[i]));
        double tolerance = 1e-6 + 1e-5 * scale;
        CHECK(fabs((double)y[i] - ref) <= tolerance);
        if (vector) CHECK(fabs((double)y[i] - serial[i]) <= tolerance);
        else CHECK(y[i] == serial[i]);
    }
}

static void compare_kernels(const CsrMatrix *a)
{
    static float x[COLS + 1];
    static int decoy[ENTRIES];  /* Zero indices expose accidental 32-bit reads. */
    float serial[ROWS], y[ROWS];
    uint16_t packed[ENTRIES];
    CHECK(a->rows <= ROWS && a->cols <= COLS + 1 && a->nnz <= ENTRIES);
    bool fits = a->cols <= COLS;
    CHECK(spmv_pack_indices(a, packed) == fits);
    if (fits) {
        for (int j = 0; j < a->nnz; ++j) CHECK(packed[j] == a->col_ind[j]);
    }
    bool avx2 = spmv_avx2_available();
    if (!avx2) CHECK(spmv_simd(a, x, y, 1, true, NULL) == 0);
    for (int p = 1; p <= 4; p *= 2) {
        int cuts[5];
        CHECK(spmv_make_cuts(a->row_ptr, a->rows, p, cuts));
        for (int mode = 0; mode < 4; ++mode) {
            bool vector = (mode & 1) != 0, narrow = (mode & 2) != 0;
            if ((vector && !avx2) || (narrow && !fits)) continue;
            CsrMatrix input = *a;
            if (narrow) input.col_ind = decoy;
            for (int i = 0; i < a->rows; ++i) y[i] = NAN;
            /* Reuse y to catch accumulation or skipped writes, including empty rows. */
            for (int pass = 0; pass < 3; ++pass) {
                for (int j = 0; j < a->cols; ++j)
                    x[j] = pass == 1 ? 0.0f : (float)((j + pass * 11) % 97 - 48) / 13.0f;
                spmv_csr(a->row_ptr, a->col_ind, a->values, a->rows, x, serial);
                CHECK(spmv_simd(&input, x, y, p, vector, narrow ? packed : NULL) == p);
                check_rows(a, x, y, serial, vector);
                if (vector) {
                    float balanced[ROWS];
                    for (int i = 0; i < a->rows; ++i) balanced[i] = NAN;
                    CHECK(spmv_avx2_partitioned(&input, x, balanced, p,
                                                narrow ? packed : NULL, cuts) == p);
                    for (int i = 0; i < a->rows; ++i) CHECK(balanced[i] == y[i]);
                }
            }
        }
    }
}

int main(void)
{
    omp_set_dynamic(0);
    /* Widths 0..71 exercise all alignment offsets, short rows and every tail. */
    int ptr[ROWS + 1] = {0}, col[ENTRIES];
    float val[ENTRIES];
    for (int i = 0; i < ROWS; ++i) {
        ptr[i + 1] = ptr[i] + i;
        for (int k = 0; k < i; ++k) {
            int j = ptr[i] + k;
            col[j] = k == 0 ? 65535 : k == 1 ? 32768 : k == 2 ? 32767 : k;
            val[j] = (float)(j % 37 - 18) / 7.0f;
        }
    }
    CsrMatrix mixed = {ROWS, COLS, ENTRIES, ptr, col, val};
    compare_kernels(&mixed);

    int broken[] = {0, 31, 30, ROWS};
    float unused[1] = {0};
    CHECK(!spmv_avx2_partitioned(&mixed, unused, unused, 3, NULL, broken));
    CHECK(!spmv_avx2_partitioned(&mixed, unused, unused, 1, NULL, NULL));

    int zeros[] = {0, 0, 0, 0};
    CsrMatrix empty = {3, 7, 0, zeros, NULL, NULL};
    compare_kernels(&empty);

    /* Reject a wide matrix even if all stored indices would fit. */
    mixed.cols = COLS + 1;
    compare_kernels(&mixed);
    col[0] = col[ptr[32]] = COLS;
    compare_kernels(&mixed);

    /* Reject invalid indices before the narrowing cast, even if representable. */
    int bounds[] = {0, 2}, bad[] = {1, 7};
    uint16_t packed[2];
    CsrMatrix invalid = {1, 7, 2, bounds, bad, val};
    CHECK(!spmv_pack_indices(&invalid, packed));
    bad[1] = -1;
    CHECK(!spmv_pack_indices(&invalid, packed));
    puts(spmv_avx2_available() ? "Scalar and AVX2 CSR tests passed."
                              : "Scalar CSR tests passed. AVX2 unavailable.");
    return EXIT_SUCCESS;
}
