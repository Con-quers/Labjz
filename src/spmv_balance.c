#include "spmv_balance.h"
#include "spmv_omp.h"

#include <omp.h>

/* Find the row boundary nearest to each ideal cumulative work target.
   Keeping the target scaled by threads avoids floating-point rounding. */
bool spmv_make_cuts(const int *row_ptr, int rows, int threads, int *cuts)
{
    if (!row_ptr || !cuts || rows < 1 || threads < 1 || row_ptr[0] != 0 ||
        row_ptr[rows] < 0) return false;

    int nnz = row_ptr[rows];
    cuts[0] = 0;
    cuts[threads] = rows;
    for (int t = 1; t < threads; ++t) {
        if (nnz == 0) {
            cuts[t] = (int)((int64_t)rows * t / threads);
            continue;
        }
        int64_t target = (int64_t)nnz * t;
        int lo = 0, hi = rows;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if ((int64_t)row_ptr[mid] * threads < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo > 0 && target - (int64_t)row_ptr[lo - 1] * threads <=
                      (int64_t)row_ptr[lo] * threads - target)
            --lo;
        cuts[t] = lo;
    }
    return true;
}

static inline float dot_row(const CsrMatrix *a, const float *x, int i)
{
    float sum = 0.0f;
    for (int j = a->row_ptr[i]; j < a->row_ptr[i + 1]; ++j)
        sum += a->values[j] * x[a->col_ind[j]];
    return sum;
}

int spmv_balanced(const CsrMatrix *a, const float *x, float *y, int threads,
                  SpmvSchedule policy, int chunk, const int *cuts, int *work)
{
    if (!a || !x || !y || threads < 1 || (policy == SPMV_NNZ && !cuts) ||
        (policy == SPMV_DYNAMIC && chunk < 1) ||
        (policy != SPMV_STATIC && policy != SPMV_DYNAMIC && policy != SPMV_NNZ))
        return 0;

    /* The timed static baseline is exactly the original V1.1 implementation. */
    if (policy == SPMV_STATIC && !work)
        return spmv_csr_omp(a->row_ptr, a->col_ind, a->values, a->rows, x, y, threads);

    int team = 0;
    #pragma omp parallel num_threads(threads) default(none) \
        shared(a, x, y, threads, policy, chunk, cuts, work, team)
    {
        int tid = omp_get_thread_num();
        int actual = omp_get_num_threads();
        if (tid == 0) team = actual;
        int assigned = 0;
        /* Only use a precomputed plan with the team size it was built for. */
        if (actual == threads) {
            if (policy == SPMV_NNZ) {
                int begin = cuts[tid], end = cuts[tid + 1];
                for (int i = begin; i < end; ++i)
                    y[i] = dot_row(a, x, i);
                if (work) assigned = a->row_ptr[end] - a->row_ptr[begin];
            } else if (policy == SPMV_STATIC) {
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < a->rows; ++i) {
                    y[i] = dot_row(a, x, i);
                    assigned += a->row_ptr[i + 1] - a->row_ptr[i];
                }
            } else if (work) {
                #pragma omp for schedule(dynamic, chunk) nowait
                for (int i = 0; i < a->rows; ++i) {
                    y[i] = dot_row(a, x, i);
                    assigned += a->row_ptr[i + 1] - a->row_ptr[i];
                }
            } else {
                /* No counters in the timed dynamic loop. */
                #pragma omp for schedule(dynamic, chunk) nowait
                for (int i = 0; i < a->rows; ++i)
                    y[i] = dot_row(a, x, i);
            }
        }
        if (work) work[tid] = assigned;
    }
    return team;
}
