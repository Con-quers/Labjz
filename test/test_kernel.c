#include "sequential.h"

#include <math.h>
#include <stdio.h>

/* All products and sums here are small multiples of 1/2, exact in float. */
static int check_row(int rows, int cols, int row, float got, double expected)
{
    if (!isfinite(got) || (double)got != expected) {
        fprintf(stderr, "%dx%d row %d: got %.9g, expected %.9g\n",
                rows, cols, row, (double)got, expected);
        return 0;
    }
    return 1;
}

static int hand_example(void)
{
    const int offsets[] = {0, 2, 2, 4, 5};
    const int columns[] = {0, 4, 1, 3, 2};
    const float values[] = {2, -3, 4, -0.5f, -1};
    const float x[] = {1, 2, -3, 4, 5};
    const double expected[] = {-13, 0, 6, 3};
    float y[] = {NAN, NAN, NAN, NAN};

    spmv_csr(offsets, columns, values, 4, x, y);
    for (int i = 0; i < 4; ++i)
        if (!check_row(4, 5, i, y[i], expected[i]))
            return 0;

    /* Reuse y to catch accumulation instead of overwriting every row. */
    const float zeros[5] = {0};
    spmv_csr(offsets, columns, values, 4, zeros, y);
    for (int i = 0; i < 4; ++i)
        if (!check_row(4, 5, i, y[i], 0))
            return 0;
    return 1;
}

enum { MAX_ROWS = 6, MAX_COLS = 7 };

static int dense_example(int rows, int cols, int level)
{
    float dense[MAX_ROWS][MAX_COLS] = {0};
    float x[MAX_COLS], y[MAX_ROWS], values[MAX_ROWS * MAX_COLS];
    int offsets[MAX_ROWS + 1] = {0}, columns[MAX_ROWS * MAX_COLS];
    int nnz = 0;

    for (int j = 0; j < cols; ++j)
        x[j] = (float)((3 * j + 2) % 7 - 3);

    for (int i = 0; i < rows; ++i) {
        y[i] = NAN;
        for (int j = 0; j < cols; ++j) {
            if ((2 * i + 3 * j) % 5 < level) {
                dense[i][j] = (float)((i + j) % 2 ? -(i + 1) : j + 1);
                columns[nnz] = j;
                values[nnz++] = dense[i][j];
            }
        }
        offsets[i + 1] = nnz;
    }

    spmv_csr(offsets, columns, values, rows, x, y);
    for (int i = 0; i < rows; ++i) {
        double expected = 0;
        for (int j = 0; j < cols; ++j)
            expected += (double)dense[i][j] * x[j];
        if (!check_row(rows, cols, i, y[i], expected)) {
            fprintf(stderr, "density level %d/5\n", level);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    if (!hand_example())
        return 1;
    for (int rows = 1; rows <= MAX_ROWS; ++rows)
        for (int cols = 1; cols <= MAX_COLS; ++cols)
            for (int level = 0; level <= 5; ++level)
                if (!dense_example(rows, cols, level))
                    return 1;
    puts("Serial CSR passed the hand example and all dense reference cases.");
    return 0;
}
