#include "csr_input.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void csr_free(CsrMatrix *m)
{
    if (!m) return;
    free(m->row_ptr);
    free(m->col_ind);
    free(m->values);
    *m = (CsrMatrix){0};
}

static bool allocate_matrix(CsrMatrix *m, int rows, int cols, int nnz)
{
    if (rows <= 0 || rows > CSR_MAX_DIM || cols <= 0 || cols > CSR_MAX_DIM ||
        nnz < 0 || nnz > CSR_MAX_NNZ ||
        (size_t)rows + 1 > SIZE_MAX / sizeof(int) ||
        (size_t)nnz > SIZE_MAX / sizeof(int) ||
        (size_t)nnz > SIZE_MAX / sizeof(float)) return false;

    *m = (CsrMatrix){.rows = rows, .cols = cols, .nnz = nnz};
    m->row_ptr = calloc((size_t)rows + 1, sizeof(int));
    if (nnz) {
        m->col_ind = malloc((size_t)nnz * sizeof(int));
        m->values = malloc((size_t)nnz * sizeof(float));
    }
    if (!m->row_ptr || (nnz && (!m->col_ind || !m->values))) {
        csr_free(m);
        return false;
    }
    return true;
}

/* Fixed-width mixing instead of libc rand(), which varies by platform. */
static uint32_t next_u32(uint32_t *state)
{
    uint32_t x = (*state += UINT32_C(0x9e3779b9));
    x = (x ^ (x >> 16)) * UINT32_C(0x85ebca6b);
    x = (x ^ (x >> 13)) * UINT32_C(0xc2b2ae35);
    return x ^ (x >> 16);
}

static int draw_index(uint32_t *state, uint32_t bound)
{
    /* Discard the incomplete residue block to avoid modulo bias. */
    uint32_t cutoff = (0u - bound) % bound;
    uint32_t x;
    do {
        x = next_u32(state);
    } while (x < cutoff);
    return (int)(x % bound);
}

static int compare_index(const void *a, const void *b)
{
    return *(const int *)a - *(const int *)b;  /* Both indices are nonnegative. */
}

bool csr_generate(CsrMatrix *out, int rows, int cols, int per_row, uint32_t seed)
{
    return csr_generate_pattern(out, rows, cols, per_row, seed, CSR_UNIFORM);
}

/* Map each original row to its output slot without duplicating the CSR data. */
static int *shuffled_rows(int rows, uint32_t seed)
{
    int *dest = malloc((size_t)rows * sizeof *dest);
    if (!dest) return NULL;
    for (int r = 0; r < rows; ++r) dest[r] = r;
    for (int r = rows - 1; r > 0; --r) {
        int pick = draw_index(&seed, (uint32_t)(r + 1));
        int tmp = dest[r];
        dest[r] = dest[pick];
        dest[pick] = tmp;
    }
    return dest;
}

bool csr_generate_pattern(CsrMatrix *out, int rows, int cols, int per_row,
                          uint32_t seed, CsrPattern pattern)
{
    if (!out || rows <= 0 || cols <= 0 || per_row < 0 || per_row > cols ||
        per_row > CSR_MAX_NNZ / rows || (size_t)cols > SIZE_MAX / sizeof(int))
        return false;
    if (pattern != CSR_UNIFORM && pattern != CSR_CLUSTERED && pattern != CSR_SHUFFLED)
        return false;
    if (pattern != CSR_UNIFORM && (rows % 8 || per_row % 4 || per_row / 4 > cols / 25))
        return false;
    if (!allocate_matrix(out, rows, cols, rows * per_row)) return false;
    if (!per_row) return true;

    /* A separate RNG stream changes only row placement. Both nonuniform
       patterns generate the same columns and values in the same order. */
    int *dest = NULL;
    if (pattern == CSR_SHUFFLED)
        dest = shuffled_rows(rows, seed ^ UINT32_C(0x5a17c9e3));
    int *pool = malloc((size_t)cols * sizeof(int));
    if (!pool || (pattern == CSR_SHUFFLED && !dest)) {
        free(dest);
        free(pool);
        csr_free(out);
        return false;
    }
    for (int c = 0; c < cols; ++c) pool[c] = c;

    for (int r = 0; r < rows; ++r) {
        int target = dest ? dest[r] : r;
        int width = per_row;
        if (pattern != CSR_UNIFORM)
            width = (r < rows / 8 ? 25 : 1) * (per_row / 4);
        out->row_ptr[target + 1] = width;
    }
    for (int r = 0; r < rows; ++r) out->row_ptr[r + 1] += out->row_ptr[r];

    for (int r = 0; r < rows; ++r) {
        int target = dest ? dest[r] : r;
        int start = out->row_ptr[target];
        int width = out->row_ptr[target + 1] - start;
        /* Partial Fisher-Yates: pool remains a full permutation for the next row. */
        for (int j = 0; j < width; ++j) {
            int pick = j + draw_index(&seed, (uint32_t)(cols - j));
            int chosen = pool[pick];
            pool[pick] = pool[j];
            pool[j] = chosen;
            out->col_ind[start + j] = chosen;

            uint32_t bits = next_u32(&seed);
            float value = (float)(1u + (bits & 1023u)) / 1024.0f;
            out->values[start + j] = (bits >> 31) ? -value : value;
        }
        qsort(out->col_ind + start, (size_t)width, sizeof(int), compare_index);
    }
    free(dest);
    free(pool);
    return true;
}

typedef struct {
    int row, col;
    float value;
} Entry;

static bool parse_integer(char **cursor, int *value)
{
    char *end;
    errno = 0;
    long n = strtol(*cursor, &end, 10);
    if (end == *cursor || errno || n < 0 || n > INT_MAX ||
        (*end && !isspace((unsigned char)*end))) return false;
    *cursor = end;
    *value = (int)n;
    return true;
}

static bool read_record(FILE *input, int *a, int *b, int *count, float *value)
{
    char line[256], *cursor;
    do {
        if (!fgets(line, sizeof line, input)) return false;
        if (!strchr(line, '\n') && !feof(input)) return false;
        cursor = line + strspn(line, " \t\r\n");
    } while (!*cursor);
    if (!parse_integer(&cursor, a) || !parse_integer(&cursor, b)) return false;
    if (count) {
        if (!parse_integer(&cursor, count)) return false;
    } else {
        char *end;
        errno = 0;
        *value = strtof(cursor, &end);
        if (end == cursor || errno || !isfinite(*value)) return false;
        cursor = end;
    }
    return cursor[strspn(cursor, " \t\r\n")] == '\0';
}

bool csr_load(CsrMatrix *out, const char *path)
{
    if (!out || !path) return false;
    FILE *input = fopen(path, "r");
    if (!input) return false;

    bool ok = false;
    int rows, cols, nnz;
    Entry *entries = NULL;
    if (!read_record(input, &rows, &cols, &nnz, NULL) ||
        (size_t)nnz > SIZE_MAX / sizeof(Entry) ||
        !allocate_matrix(out, rows, cols, nnz)) goto done;

    if (nnz) {
        entries = malloc((size_t)nnz * sizeof(Entry));
        if (!entries) goto done;
    }
    for (int i = 0; i < nnz; ++i) {
        Entry *e = &entries[i];
        if (!read_record(input, &e->row, &e->col, NULL, &e->value) ||
            e->row < 1 || e->row > rows || e->col < 1 || e->col > cols)
            goto done;
        ++out->row_ptr[e->row - 1];
    }
    int ch;
    while ((ch = fgetc(input)) != EOF) {
        if (!isspace(ch)) goto done;
    }
    if (ferror(input)) goto done;

    /* Prefix sums hold row ends. Reverse scatter preserves file order within
       each row and leaves row_ptr pointing at the corresponding row starts. */
    for (int r = 1; r < rows; ++r) out->row_ptr[r] += out->row_ptr[r - 1];
    out->row_ptr[rows] = nnz;
    for (int i = nnz; i > 0; --i) {
        const Entry *e = &entries[i - 1];
        int slot = --out->row_ptr[e->row - 1];
        out->col_ind[slot] = e->col - 1;
        out->values[slot] = e->value;
    }
    ok = true;

done:
    free(entries);
    fclose(input);
    if (!ok) csr_free(out);
    return ok;
}
