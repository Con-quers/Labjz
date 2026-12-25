#ifndef SPMV_OMP_H
#define SPMV_OMP_H

/* Each row is owned by one thread. Return the actual size of the team. */
int spmv_csr_omp(const int *row_ptr, const int *col_ind, const float *values,
                 int num_rows, const float *x, float *y, int threads);

#endif
