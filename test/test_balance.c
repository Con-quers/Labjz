#include "csr_input.h"
#include "sequential.h"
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

enum { ROWS = 256, COLS = 128, MAX_THREADS = 4 };

static void check_partition(const CsrMatrix *a, int p, int *cuts)
{
    CHECK(spmv_make_cuts(a->row_ptr, a->rows, p, cuts));
    CHECK(cuts[0] == 0 && cuts[p] == a->rows);
    for (int t = 0; t < p; ++t) {
        CHECK(cuts[t] >= 0 && cuts[t] <= cuts[t + 1] && cuts[t + 1] <= a->rows);
        if (!a->nnz) {
            int count = cuts[t + 1] - cuts[t];
            CHECK(count >= a->rows / p && count <= (a->rows + p - 1) / p);
        } else {
            /* Exhaustive nearest-boundary oracle on the small fixtures. */
            int distance = abs(p * a->row_ptr[cuts[t]] - t * a->nnz);
            for (int r = 0; r <= a->rows; ++r)
                CHECK(distance <= abs(p * a->row_ptr[r] - t * a->nnz));
        }
    }
}

static void compare_schedules(const CsrMatrix *a, bool clustered)
{
    float x[COLS], expected[ROWS], actual[ROWS];
    CHECK(a->rows <= ROWS && a->cols <= COLS);
    for (int j = 0; j < a->cols; ++j) x[j] = (float)(j % 13 - 6) / 7.0f;
    spmv_csr(a->row_ptr, a->col_ind, a->values, a->rows, x, expected);
    const SpmvSchedule policies[] = {SPMV_STATIC, SPMV_DYNAMIC, SPMV_NNZ};
    for (int p = 1; p <= MAX_THREADS; p *= 2) {
        int cuts[MAX_THREADS + 1], static_peak = 0;
        check_partition(a, p, cuts);
        for (size_t s = 0; s < sizeof policies / sizeof policies[0]; ++s) {
            SpmvSchedule policy = policies[s];
            int work[MAX_THREADS] = {0};
            /* Test both the timed path and the separate work-counting path. */
            for (int profile = 0; profile < 2; ++profile) {
                for (int i = 0; i < a->rows; ++i) actual[i] = NAN;
                CHECK(spmv_balanced(a, x, actual, p, policy, 3,
                                    policy == SPMV_NNZ ? cuts : NULL,
                                    profile ? work : NULL) == p);
                for (int i = 0; i < a->rows; ++i)
                    CHECK(isfinite(actual[i]) && actual[i] == expected[i]);
            }
            int total = 0, peak = 0;
            for (int t = 0; t < p; ++t) {
                CHECK(work[t] >= 0);
                total += work[t];
                if (work[t] > peak) peak = work[t];
                if (policy == SPMV_NNZ)
                    CHECK(work[t] == a->row_ptr[cuts[t + 1]] - a->row_ptr[cuts[t]]);
            }
            CHECK(total == a->nnz);
            if (policy == SPMV_STATIC) static_peak = peak;
            if (policy == SPMV_NNZ && clustered && p > 1) CHECK(peak < static_peak);
        }
    }
}

int main(void)
{
    omp_set_dynamic(0);
    /* Prefix products exceed INT_MAX here, without allocating any entries. */
    int prefix[65], bounds[65];
    for (int r = 0; r <= 64; ++r) prefix[r] = r * (CSR_MAX_NNZ / 64);
    CHECK(spmv_make_cuts(prefix, 64, 64, bounds));
    for (int t = 0; t <= 64; ++t) CHECK(bounds[t] == t);

    /* Empty rows around one indivisible row, fewer rows than workers. */
    int offsets[] = {0, 0, 7, 7}, columns[] = {0, 1, 2, 3, 4, 5, 6};
    float values[] = {1, -2, 3, -4, 5, -6, 7};
    CsrMatrix single = {3, 7, 7, offsets, columns, values};
    compare_schedules(&single, false);
    CsrMatrix a = {0};
    CHECK(csr_generate(&a, 11, 7, 0, 0));
    compare_schedules(&a, false);
    csr_free(&a);

    const CsrPattern patterns[] = {CSR_UNIFORM, CSR_CLUSTERED, CSR_SHUFFLED};
    for (size_t i = 0; i < sizeof patterns / sizeof patterns[0]; ++i) {
        CHECK(csr_generate_pattern(&a, ROWS, COLS, 16, 2026, patterns[i]));
        compare_schedules(&a, patterns[i] == CSR_CLUSTERED);
        csr_free(&a);
    }
    puts("CSR partitions, worker loads and all three schedules passed.");
    return EXIT_SUCCESS;
}
