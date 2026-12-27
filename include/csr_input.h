#ifndef CSR_INPUT_H
#define CSR_INPUT_H

#include <stdbool.h>
#include <stdint.h>

#define CSR_MAX_DIM 16777216
#define CSR_MAX_NNZ 67108864

typedef struct {
    int rows, cols, nnz;
    int *row_ptr, *col_ind;
    float *values;
} CsrMatrix;

typedef enum { CSR_UNIFORM, CSR_CLUSTERED, CSR_SHUFFLED } CsrPattern;

/* Pass an empty matrix, e.g. CsrMatrix a = {0}. On failure it stays empty. */
bool csr_generate(CsrMatrix *out, int rows, int cols, int per_row, uint32_t seed);

/* For nonuniform patterns, rows must be divisible by 8 and the mean row
   length K by 4. One eighth of rows have 25K/4 entries, the rest K/4. */
bool csr_generate_pattern(CsrMatrix *out, int rows, int cols, int per_row,
                          uint32_t seed, CsrPattern pattern);

/* Header: rows cols nnz. Then one 1-based row column value triple per line.
   Explicit zeros and duplicate entries count toward nnz, as in the upstream data. */
bool csr_load(CsrMatrix *out, const char *path);

void csr_free(CsrMatrix *m);

#endif
