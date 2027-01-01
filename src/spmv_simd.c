#include "spmv_simd.h"
#include "spmv_omp.h"

#include <omp.h>
#include <stddef.h>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define AVX2_TARGET __attribute__((target("avx2")))
#endif

bool spmv_avx2_available(void)
{
#ifdef AVX2_TARGET
    return __builtin_cpu_supports("avx2") != 0;
#else
    return false;
#endif
}

bool spmv_pack_indices(const CsrMatrix *a, uint16_t *out)
{
    if (!a || a->cols <= 0 || a->cols > 65536 || a->nnz < 0 ||
        (a->nnz && (!a->col_ind || !out))) return false;

    for (int j = 0; j < a->nnz; ++j) {
        int col = a->col_ind[j];
        if (col < 0 || col >= a->cols) return false;
        out[j] = (uint16_t)col;
    }
    return true;
}

#ifdef AVX2_TARGET
/* Keep YMM values inside the caller even at -O0. MinGW can otherwise
   place the hidden __m256 return buffer at a 16-byte aligned address. */
static inline AVX2_TARGET __attribute__((always_inline))
__m256 products8(const float *values, const float *x,
                 const int *cols, const uint16_t *packed, int j)
{
    __m256i indices;
    if (packed) {
        __m128i narrow = _mm_loadu_si128((const __m128i *)(packed + j));
        indices = _mm256_cvtepu16_epi32(narrow);
    } else {
        indices = _mm256_loadu_si256((const __m256i *)(cols + j));
    }
    __m256 gathered = _mm256_i32gather_ps(x, indices, 4);
    return _mm256_mul_ps(_mm256_loadu_ps(values + j), gathered);
}

static inline AVX2_TARGET float dot_avx2(const float *values, const float *x,
                                         const int *cols, const uint16_t *packed,
                                         int j, int end)
{
    float sum = 0.0f;
    if (end - j >= 8) {
        /* Two independent accumulators shorten the dependency chain. */
        __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
        for (; end - j >= 16; j += 16) {
            lo = _mm256_add_ps(lo, products8(values, x, cols, packed, j));
            hi = _mm256_add_ps(hi, products8(values, x, cols, packed, j + 8));
        }
        if (end - j >= 8) {
            lo = _mm256_add_ps(lo, products8(values, x, cols, packed, j));
            j += 8;
        }
        __m256 lanes = _mm256_add_ps(lo, hi);
        __m128 pairs = _mm_add_ps(_mm256_castps256_ps128(lanes),
                                  _mm256_extractf128_ps(lanes, 1));
        pairs = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
        sum = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
    }
    /* Never gather across the row boundary. Short rows use this path only. */
    for (; j < end; ++j)
        sum += values[j] * x[packed ? packed[j] : cols[j]];
    return sum;
}

/* Each OpenMP worker enters the AVX2 target function once per SpMV call.
   The outer parallel region and runtime dispatch remain baseline code. */
static AVX2_TARGET void avx2_rows(const CsrMatrix *a, const float *x, float *y,
                                  const uint16_t *packed, const int *cuts)
{
    if (cuts) {
        int t = omp_get_thread_num();
        int begin = cuts[t], end = cuts[t + 1];
        if (packed) {
            for (int i = begin; i < end; ++i)
                y[i] = dot_avx2(a->values, x, NULL, packed, a->row_ptr[i], a->row_ptr[i + 1]);
        } else {
            for (int i = begin; i < end; ++i)
                y[i] = dot_avx2(a->values, x, a->col_ind, NULL, a->row_ptr[i], a->row_ptr[i + 1]);
        }
        return;
    }
    if (packed) {
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < a->rows; ++i)
            y[i] = dot_avx2(a->values, x, NULL, packed, a->row_ptr[i], a->row_ptr[i + 1]);
    } else {
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < a->rows; ++i)
            y[i] = dot_avx2(a->values, x, a->col_ind, NULL, a->row_ptr[i], a->row_ptr[i + 1]);
    }
}
#endif

static int dispatch(const CsrMatrix *a, const float *x, float *y, int threads,
                    bool use_avx2, const uint16_t *packed, const int *cuts)
{
    if (!a || !x || !y || !a->row_ptr || threads < 1 || a->rows < 1 || a->cols < 1 ||
        a->nnz < 0 || (a->nnz && (!a->values || (!packed && !a->col_ind))) ||
        (packed && a->cols > 65536) || (use_avx2 && !spmv_avx2_available())) return 0;

    if (!use_avx2 && !packed)
        return spmv_csr_omp(a->row_ptr, a->col_ind, a->values, a->rows, x, y, threads);

    int team = 0;
    #pragma omp parallel num_threads(threads) default(none) \
        shared(a, x, y, packed, use_avx2, team, threads, cuts)
    {
        if (omp_get_thread_num() == 0) team = omp_get_num_threads();
#ifdef AVX2_TARGET
        if (use_avx2) {
            if (omp_get_num_threads() == threads)
                avx2_rows(a, x, y, packed, cuts);
        } else
#endif
        {
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < a->rows; ++i) {
                float sum = 0.0f;
                for (int j = a->row_ptr[i]; j < a->row_ptr[i + 1]; ++j)
                    sum += a->values[j] * x[packed[j]];
                y[i] = sum;
            }
        }
    }
    return team;
}

int spmv_simd(const CsrMatrix *a, const float *x, float *y, int threads,
              bool use_avx2, const uint16_t *packed)
{
    return dispatch(a, x, y, threads, use_avx2, packed, NULL);
}

int spmv_avx2_partitioned(const CsrMatrix *a, const float *x, float *y, int threads,
                          const uint16_t *packed, const int *cuts)
{
    if (!cuts || threads < 1 || !a || cuts[0] != 0 || cuts[threads] != a->rows)
        return 0;
    for (int t = 0; t < threads; ++t)
        if (cuts[t] > cuts[t + 1]) return 0;
    return dispatch(a, x, y, threads, true, packed, cuts);
}
