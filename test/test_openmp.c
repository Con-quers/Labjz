#include "csr_input.h"
#include "sequential.h"
#include "spmv_omp.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>

enum { ROWS = 257, COLS = 263 };

static bool compare_kernels(const CsrMatrix *a)
{
    float x[COLS], expected[ROWS], actual[ROWS];
    for (int threads = 1; threads <= 4; threads *= 2) {
        for (int i = 0; i < a->rows; ++i) actual[i] = NAN;
        /* Reuse the output across nonzero, zero and changed inputs. */
        for (int pass = 0; pass < 3; ++pass) {
            for (int j = 0; j < a->cols; ++j)
                x[j] = pass == 1 ? 0.0f : (float)((j + 5 * pass) % 17 - 8) / 4.0f;
            spmv_csr(a->row_ptr, a->col_ind, a->values, a->rows, x, expected);
            int used = spmv_csr_omp(a->row_ptr, a->col_ind, a->values, a->rows,
                                    x, actual, threads);
            if (used != threads) {
                fprintf(stderr, "Requested %d threads, got %d\n", threads, used);
                return false;
            }
            /* Parallelism is across rows only, preserving each row's sum order. */
            for (int i = 0; i < a->rows; ++i) {
                if (!isfinite(actual[i]) || actual[i] != expected[i]) {
                    fprintf(stderr, "%dx%d nnz=%d threads=%d pass=%d row=%d: "
                            "OpenMP=%.9g serial=%.9g\n", a->rows, a->cols, a->nnz,
                            threads, pass, i, (double)actual[i], (double)expected[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

int main(void)
{
    omp_set_dynamic(0);

    /* Fewer rows than workers, unequal lengths and an empty middle row. */
    int offsets[] = {0, 1, 1, 7};
    int columns[] = {6, 0, 1, 2, 3, 5, 6};
    float values[] = {-2, 1, -3, 0.5f, 2, 4, -1};
    CsrMatrix small = {3, 7, 7, offsets, columns, values};
    if (!compare_kernels(&small)) return 1;

    /* Odd row count forces a remainder for both 2 and 4 workers. */
    const int widths[] = {0, 11, COLS};
    for (size_t k = 0; k < sizeof widths / sizeof widths[0]; ++k) {
        CsrMatrix a = {0};
        if (!csr_generate(&a, ROWS, COLS, widths[k], 2026)) {
            fputs("Cannot generate OpenMP test matrix\n", stderr);
            return 1;
        }
        bool ok = compare_kernels(&a);
        csr_free(&a);
        if (!ok) return 1;
    }
    puts("OpenMP matches serial CSR for 1, 2 and 4 threads.");
    return 0;
}
