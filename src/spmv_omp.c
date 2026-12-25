#include "spmv_omp.h"

#include <omp.h>

int spmv_csr_omp(const int *row_ptr, const int *col_ind, const float *values,
                 int num_rows, const float *x, float *y, int threads)
{
    if (threads < 1) return 0;
    int team_size = 0;
    #pragma omp parallel num_threads(threads) default(none) \
        shared(row_ptr, col_ind, values, num_rows, x, y, team_size)
    {
        if (omp_get_thread_num() == 0) {
            team_size = omp_get_num_threads();
        }

        /* Keep the serial accumulation order within a row. Only y[i] is written. */
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < num_rows; ++i) {
            float sum = 0.0f;
            for (int j = row_ptr[i]; j < row_ptr[i + 1]; ++j)
                sum += values[j] * x[col_ind[j]];
            y[i] = sum;
        }
    } /* Joining the team completes all writes before the caller reads y. */
    return team_size;
}
