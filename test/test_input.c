#include "csr_input.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Remain active when the benchmark is built with -DNDEBUG. */
#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void test_generator(void)
{
    CsrMatrix a = {0};
    /* Seed-zero fixture also catches accidental changes to the dataset. */
    const int columns[] = {1, 3, 4, 0, 1, 2};
    const int scaled[] = {1012, 448, -158, -742, 240, 924};
    CHECK(csr_generate(&a, 2, 5, 3, 0));
    CHECK(a.rows == 2 && a.cols == 5 && a.nnz == 6);
    for (int i = 0; i < 6; ++i) {
        CHECK(a.col_ind[i] == columns[i]);
        CHECK(a.values[i] * 1024 == scaled[i]);
    }
    csr_free(&a);

    for (int k = 0; k <= 17; ++k) {
        CHECK(csr_generate(&a, 13, 17, k, UINT32_MAX));
        CHECK(a.nnz == 13 * k && a.row_ptr[0] == 0);
        for (int r = 0; r < a.rows; ++r) {
            CHECK(a.row_ptr[r + 1] == (r + 1) * k);
            int previous = -1;
            for (int j = a.row_ptr[r]; j < a.row_ptr[r + 1]; ++j) {
                CHECK(previous < a.col_ind[j] && a.col_ind[j] < a.cols);
                CHECK(a.values[j] != 0 && fabsf(a.values[j]) <= 1);
                previous = a.col_ind[j];
            }
        }
        csr_free(&a);
    }
    CHECK(!csr_generate(&a, 0, 2, 1, 0));
    CHECK(!csr_generate(&a, 3, 2, -1, 0));
    CHECK(!csr_generate(&a, 3, 2, 3, 0));
    CHECK(!csr_generate(&a, 1, CSR_MAX_DIM + 1, 0, 0));
    CHECK(!csr_generate(&a, CSR_MAX_DIM, 1000, 1000, 0));
    CHECK(!a.row_ptr && !a.col_ind && !a.values);
    csr_free(&a);
}

static bool same_row(const CsrMatrix *a, int i, const CsrMatrix *b, int j)
{
    int left = a->row_ptr[i], right = b->row_ptr[j];
    int width = a->row_ptr[i + 1] - left;
    if (width != b->row_ptr[j + 1] - right) return false;
    for (int k = 0; k < width; ++k) {
        if (a->col_ind[left + k] != b->col_ind[right + k] ||
            a->values[left + k] != b->values[right + k]) return false;
    }
    return true;
}

static void test_patterns(void)
{
    enum { ROWS = 64, COLS = 100, K = 16 };
    CsrMatrix uniform = {0}, clustered = {0}, shuffled = {0}, copy = {0};
    CHECK(csr_generate(&uniform, ROWS, COLS, K, 2026));
    CHECK(csr_generate_pattern(&copy, ROWS, COLS, K, 2026, CSR_UNIFORM));
    for (int r = 0; r < ROWS; ++r) CHECK(same_row(&uniform, r, &copy, r));
    csr_free(&copy);
    csr_free(&uniform);

    CHECK(csr_generate_pattern(&clustered, ROWS, COLS, K, 2026, CSR_CLUSTERED));
    CHECK(csr_generate_pattern(&shuffled, ROWS, COLS, K, 2026, CSR_SHUFFLED));
    CHECK(csr_generate_pattern(&copy, ROWS, COLS, K, 2026, CSR_SHUFFLED));
    CHECK(clustered.nnz == ROWS * K && shuffled.nnz == ROWS * K);
    CHECK(clustered.row_ptr[ROWS] == clustered.nnz && shuffled.row_ptr[ROWS] == shuffled.nnz);

    bool used[ROWS] = {false}, moved_long_row = false;
    for (int r = 0; r < ROWS; ++r) {
        int width = clustered.row_ptr[r + 1] - clustered.row_ptr[r];
        CHECK(width == (r < ROWS / 8 ? 100 : 4));
        CHECK(same_row(&shuffled, r, &copy, r));
        if (r >= ROWS / 8 && shuffled.row_ptr[r + 1] - shuffled.row_ptr[r] == 100)
            moved_long_row = true;
        /* Match whole rows exactly once, including their FP32 values. */
        int j = 0;
        while (j < ROWS && (used[j] || !same_row(&clustered, r, &shuffled, j))) ++j;
        CHECK(j < ROWS);
        used[j] = true;
    }
    CHECK(moved_long_row);
    csr_free(&copy);
    csr_free(&shuffled);
    csr_free(&clustered);

    CHECK(csr_generate_pattern(&copy, 8, 1, 0, 0, CSR_SHUFFLED));
    CHECK(copy.nnz == 0 && copy.row_ptr[8] == 0);
    csr_free(&copy);
    CHECK(!csr_generate_pattern(&copy, 7, 25, 4, 0, CSR_CLUSTERED));
    CHECK(!csr_generate_pattern(&copy, 8, 25, 3, 0, CSR_SHUFFLED));
    CHECK(!csr_generate_pattern(&copy, 8, 24, 4, 0, CSR_CLUSTERED));
    CHECK(!csr_generate_pattern(&copy, 8, 25, 4, 0, (CsrPattern)99));
    CHECK(!csr_generate_pattern(&copy, CSR_MAX_DIM, 100, 16, 0, CSR_SHUFFLED));
    CHECK(!copy.row_ptr && !copy.col_ind && !copy.values);
}

static bool load_text(CsrMatrix *a, const char *text)
{
    const char *path = "labjz_csr_input_fixture.tmp";
    FILE *f = fopen(path, "wx");
    CHECK(f != NULL);
    CHECK(fputs(text, f) >= 0);
    CHECK(fclose(f) == 0);
    bool ok = csr_load(a, path);
    CHECK(remove(path) == 0);
    return ok;
}

static void test_loader(void)
{
    CsrMatrix a = {0};
    CHECK(load_text(&a, "3 4 4\n3 2 -2e0\n1 4 3.5\n1 1 0\n3 2 1"));
    CHECK(a.rows == 3 && a.cols == 4 && a.nnz == 4);
    CHECK(a.row_ptr[0] == 0 && a.row_ptr[1] == 2);
    CHECK(a.row_ptr[2] == 2 && a.row_ptr[3] == 4);
    CHECK(a.col_ind[0] == 3 && a.values[0] == 3.5f);
    CHECK(a.col_ind[1] == 0 && a.values[1] == 0);
    CHECK(a.col_ind[2] == 1 && a.values[2] == -2);
    CHECK(a.col_ind[3] == 1 && a.values[3] == 1);
    csr_free(&a);
    CHECK(load_text(&a, "2 3 0\n\n"));
    CHECK(a.nnz == 0 && !a.row_ptr[0] && !a.row_ptr[1] && !a.row_ptr[2]);
    csr_free(&a);

    const char *invalid[] = {
        "", "-1 2 1\n", "16777217 1 0\n", "1 1 67108865\n",
        "1 1 1\n", "1 1 0\n1 1 2\n", "1 1 1\n0 1 2\n",
        "1 1 1\n1 2 3\n", "1 1 1\n1 1 nan\n", "1 1 1\n1 1 3 extra\n",
        "1 1 1\n1 1 1e300\n", "1 1 1\n1 1 1\nextra"
    };
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
        CHECK(!load_text(&a, invalid[i]));
        CHECK(!a.row_ptr && !a.col_ind && !a.values);
    }
}

int main(void)
{
    test_generator();
    test_patterns();
    test_loader();
    puts("CSR input tests passed");
    return EXIT_SUCCESS;
}
