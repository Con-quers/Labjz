/* Empirical reference kernels for the FP32 SpMV Roofline comparison. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define AVX2_TARGET __attribute__((target("avx2")))
#endif

enum { CHAINS = 12, LANES = 8, WORDS = CHAINS * LANES };
typedef struct {
    const char *mode;
    int threads, samples, warmup, elements, iterations;
    bool csv;
} Options;

static const char usage[] =
    "Usage: roof_bench --mode triad|compute [--threads 8] [--samples 9] [--warmup 3]\n"
    "                  [--elements 33554432 (triad) | --iterations 8388608 (compute)] [--csv]\n";

static bool parse(int argc, char **argv, Options *opt)
{
    *opt = (Options){.threads = -1, .samples = -1, .warmup = -1, .elements = -1, .iterations = -1};
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--csv") && !opt->csv) {
            opt->csv = true;
            continue;
        }
        if (++i == argc) return false;
        const char *s = argv[i];
        if (!strcmp(key, "--mode") && !opt->mode) {
            if (strcmp(s, "triad") && strcmp(s, "compute")) return false;
            opt->mode = s;
            continue;
        }
        if (!*s || strspn(s, "0123456789") != strlen(s)) return false;
        errno = 0;
        unsigned long n = strtoul(s, NULL, 10);
        if (errno || n > 134217728UL) return false;
        if (!strcmp(key, "--threads") && opt->threads < 0 && n && n <= 256)
            opt->threads = (int)n;
        else if (!strcmp(key, "--samples") && opt->samples < 0 && n && n <= 10000)
            opt->samples = (int)n;
        else if (!strcmp(key, "--warmup") && opt->warmup < 0 && n <= 10000)
            opt->warmup = (int)n;
        else if (!strcmp(key, "--elements") && opt->elements < 0 && n && n <= 67108864)
            opt->elements = (int)n;
        else if (!strcmp(key, "--iterations") && opt->iterations < 0 && n)
            opt->iterations = (int)n;
        else return false;
    }
    if (!opt->mode) return false;
    bool triad = !strcmp(opt->mode, "triad");
    if ((triad && opt->iterations > 0) || (!triad && opt->elements > 0)) return false;
    if (opt->threads < 0) opt->threads = 8;
    if (opt->samples < 0) opt->samples = 9;
    if (opt->warmup < 0) opt->warmup = 3;
    if (opt->elements < 0) opt->elements = 1 << 25;
    if (opt->iterations < 0) opt->iterations = 1 << 23;
    return true;
}

#ifdef _WIN32
static LARGE_INTEGER frequency;
static double now(void)
{
    LARGE_INTEGER value;
    if (!QueryPerformanceCounter(&value)) return NAN;
    return (double)value.QuadPart / (double)frequency.QuadPart;
}
#else
static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return NAN;
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

#ifdef AVX2_TARGET
/* Read a runtime multiplier once outside the loop so the compiler cannot
   replace the multiplication by a sign change. x -> 65536 - x is periodic,
   exact in FP32 for every seed below, and independently checkable by parity. */
static volatile float multiplier = -1.0f;

static AVX2_TARGET void compute_worker(float *out, const float *seed, int iterations)
{
    const __m256 m = _mm256_set1_ps(multiplier);
    const __m256 b = _mm256_set1_ps(65536.0f);
    __m256 acc[CHAINS];
    #pragma GCC unroll 12
    for (int j = 0; j < CHAINS; ++j)
        acc[j] = _mm256_loadu_ps(seed + LANES * j);
    for (int i = 0; i < iterations; ++i) {
        #pragma GCC unroll 12
        for (int j = 0; j < CHAINS; ++j)
            acc[j] = _mm256_add_ps(_mm256_mul_ps(m, acc[j]), b);
    }
    #pragma GCC unroll 12
    for (int j = 0; j < CHAINS; ++j)
        _mm256_storeu_ps(out + LANES * j, acc[j]);
}
#endif

static int run_kernel(const Options *opt, bool triad, float *out, const float *x, const float *y)
{
    int team = 0;
    #pragma omp parallel num_threads(opt->threads) default(none) shared(team,opt,triad,out,x,y)
    {
        int tid = omp_get_thread_num();
        if (tid == 0) team = omp_get_num_threads();
        if (triad) {
            #pragma omp for simd schedule(static) nowait
            for (int i = 0; i < opt->elements; ++i)
                out[i] = x[i] + 1.5f * y[i];
        }
#ifdef AVX2_TARGET
        else {
            compute_worker(out + WORDS * tid, x + WORDS * tid, opt->iterations);
        }
#endif
    }
    return team;
}

static int benchmark(const Options *opt)
{
    bool triad = !strcmp(opt->mode, "triad");
    int n = triad ? opt->elements : opt->threads * WORDS;
    float *out = malloc((size_t)n * (triad ? 3u : 2u) * sizeof *out);
    double *times = malloc((size_t)opt->samples * sizeof *times);
    int status = EXIT_FAILURE;
    if (!out || !times) {
        fputs("Allocation failed.\n", stderr);
        goto cleanup;
    }
    float *x = out + n, *y = x + n;
    #pragma omp parallel for num_threads(opt->threads) schedule(static)
    for (int i = 0; i < n; ++i) {
        out[i] = NAN;
        x[i] = (float)(1 + (triad ? i % 256 : i));
        if (triad) y[i] = (float)(1 + (i / 256) % 256);
    }

    double checksum = 0;
    for (int s = -opt->warmup; s < opt->samples; ++s) {
        double start = now();
        int team = run_kernel(opt, triad, out, x, y);
        double ms = (now() - start) * 1000.0;
        if (team != opt->threads || !isfinite(ms) || ms <= 0) {
            fprintf(stderr, "Invalid sample: requested %d threads, got %d, time %.9g ms.\n",
                    opt->threads, team, ms);
            goto cleanup;
        }
        if (s >= 0) times[s] = ms;

        /* Check every output outside the timer. All terms and the checksum
           are exact dyadic numbers, so the reduction order is immaterial. */
        double sum = 0;
        int invalid = 0;
        #pragma omp parallel for num_threads(opt->threads) schedule(static) reduction(+:sum) reduction(|:invalid)
        for (int i = 0; i < n; ++i) {
            float expected = triad ? x[i] + 1.5f * y[i]
                                   : (opt->iterations % 2 ? 65536.0f - x[i] : x[i]);
            if (!isfinite(out[i]) || out[i] != expected) invalid = 1;
            sum += (double)out[i] * (1 + i % 31);
            out[i] = NAN;
        }
        if (invalid || !isfinite(sum) || sum <= 0) {
            fputs("Reference kernel validation failed.\n", stderr);
            goto cleanup;
        }
        checksum = sum;
    }
    uint64_t bytes = triad ? UINT64_C(12) * (uint64_t)n : 0;
    uint64_t flops = UINT64_C(2) * (uint64_t)n * (triad ? 1u : (uint64_t)opt->iterations);
    if (opt->csv) puts("mode,threads,sample,elapsed_ms,bytes,flops,checksum");
    for (int s = 0; s < opt->samples; ++s) {
        if (opt->csv)
            printf("%s,%d,%d,%.9f,%" PRIu64 ",%" PRIu64 ",%.17g\n",
                   opt->mode, opt->threads, s + 1, times[s], bytes, flops, checksum);
        else
            printf("%s p=%d sample=%d  %.6f ms  %.4f %s  checksum=%.17g\n",
                   opt->mode, opt->threads, s + 1, times[s],
                   (double)(triad ? bytes : flops) / (times[s] * 1e6),
                   triad ? "GB/s" : "GFLOP/s", checksum);
    }
    status = EXIT_SUCCESS;
cleanup:
    free(times);
    free(out);
    return status;
}

int main(int argc, char **argv)
{
    Options opt;
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        fputs(usage, stdout);
        return 0;
    }
    if (!parse(argc, argv, &opt)) {
        fputs(usage, stderr);
        return 2;
    }
    if (!strcmp(opt.mode, "compute")) {
#ifdef AVX2_TARGET
        if (!__builtin_cpu_supports("avx2"))
#endif
        {
            fputs("AVX2 is not supported by this build or CPU.\n", stderr);
            return EXIT_FAILURE;
        }
    }
#ifdef _WIN32
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0) return EXIT_FAILURE;
#endif
    omp_set_dynamic(0);
    return benchmark(&opt);
}
