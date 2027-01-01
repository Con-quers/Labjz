#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "csr_input.h"
#include "sequential.h"
#include "spmv_balance.h"
#include "spmv_simd.h"

#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

enum { MAX_TEAM = 256, PLAN_TRIALS = 1024 };
static const char *const patterns[] = {"uniform", "clustered", "shuffled"};
static const char *const schedules[] = {"static", "dynamic", "nnz"};

typedef struct {
    const char *path;
    const char *variant; /* NULL preserves the scheduling experiment. */
    bool avx2, compact;
    int size, per_row, warmup, samples, repeat;
    int threads; /* zero selects the original serial kernel */
    int chunk;
    CsrPattern pattern;
    SpmvSchedule schedule;
    uint32_t seed;
    bool csv;
} Options;

static void usage(FILE *out) {
    fprintf(out,
        "Usage: spmv_bench [--matrix FILE | --size N --per-row K --seed S]\n"
        "                  [--pattern uniform|clustered|shuffled]\n"
        "                  [--threads P [--schedule static|dynamic|nnz] [--chunk C]]\n"
        "                  [--variant scalar32|avx2_32|scalar16|avx2_16]\n"
        "                  [--warmup W] [--samples M] [--repeat R] [--csv]\n"
        "Defaults: N=65536 K=16 S=2026 W=5 M=9 R=10\n"
        "Input file: rows cols entries, followed by 1-based row column value triples.\n"
        "Default: original serial kernel. --threads P uses OpenMP, including P=1.\n"
        "P must be 1..256. Default schedule is static. Dynamic chunk defaults to 128 rows.\n"
        "Variants require --threads. Use static, or nnz with AVX2. 16-bit indices need cols <= 65536.\n"
        "Use --has-avx2 to check runtime support. AVX2 is never silently emulated.\n"
        "For clustered/shuffled: N divisible by 8, K divisible by 4, 25*K/4 <= N.\n"
        "K is the average entries per row. Each sample times R calls with fixed x.\n");
}

static bool parse_options(int argc, char **argv, Options *opt) {
    bool generated = false, has_schedule = false, has_pattern = false;
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--csv")) {
            opt->csv = true;
            continue;
        }
        if (++i == argc) return false;
        const char *s = argv[i];
        if (!strcmp(key, "--pattern")) {
            if (has_pattern) return false;
            has_pattern = generated = true;
            if (!strcmp(s, "uniform")) opt->pattern = CSR_UNIFORM;
            else if (!strcmp(s, "clustered")) opt->pattern = CSR_CLUSTERED;
            else if (!strcmp(s, "shuffled")) opt->pattern = CSR_SHUFFLED;
            else return false;
            continue;
        }
        if (!strcmp(key, "--schedule")) {
            if (has_schedule) return false;
            has_schedule = true;
            if (!strcmp(s, "static")) opt->schedule = SPMV_STATIC;
            else if (!strcmp(s, "dynamic")) opt->schedule = SPMV_DYNAMIC;
            else if (!strcmp(s, "nnz")) opt->schedule = SPMV_NNZ;
            else return false;
            continue;
        }
        if (!strcmp(key, "--variant")) {
            if (opt->variant) return false;
            opt->variant = s;
            opt->avx2 = !strcmp(s, "avx2_32") || !strcmp(s, "avx2_16");
            opt->compact = !strcmp(s, "scalar16") || !strcmp(s, "avx2_16");
            if (!opt->avx2 && !opt->compact && strcmp(s, "scalar32")) return false;
            continue;
        }
        if (!strcmp(key, "--matrix")) {
            if (opt->path || !*s) return false;
            opt->path = s;
            continue;
        }
        if (!*s || strspn(s, "0123456789") != strlen(s)) return false;
        char *end;
        errno = 0;
        unsigned long value = strtoul(s, &end, 10);
        if (errno || *end || value > UINT32_MAX) return false;
        if (!strcmp(key, "--size") && value > 0 && value <= CSR_MAX_DIM) {
            opt->size = (int)value;
            generated = true;
        } else if (!strcmp(key, "--per-row") && value <= CSR_MAX_DIM) {
            opt->per_row = (int)value;
            generated = true;
        } else if (!strcmp(key, "--seed")) {
            opt->seed = (uint32_t)value;
            generated = true;
        } else if (!strcmp(key, "--chunk") && !opt->chunk && value > 0 && value <= CSR_MAX_DIM) {
            opt->chunk = (int)value;
        } else if (!strcmp(key, "--threads") && !opt->threads && value > 0 && value <= MAX_TEAM) {
            opt->threads = (int)value;
        } else if (!strcmp(key, "--warmup") && value <= 1000000) {
            opt->warmup = (int)value;
        } else if (!strcmp(key, "--samples") && value > 0 && value <= 10000) {
            opt->samples = (int)value;
        } else if (!strcmp(key, "--repeat") && value > 0 && value <= 10000000) {
            opt->repeat = (int)value;
        } else {
            return false;
        }
    }
    if (has_schedule && !opt->threads) return false;
    if (opt->variant && (!opt->threads || (opt->schedule != SPMV_STATIC &&
        !(opt->avx2 && opt->schedule == SPMV_NNZ)))) return false;
    if (opt->chunk && opt->schedule != SPMV_DYNAMIC) return false;
    if (!opt->chunk && opt->schedule == SPMV_DYNAMIC) opt->chunk = 128;
    if (opt->path) return !generated;
    if (opt->compact && opt->size > 65536) return false;
    if (opt->pattern != CSR_UNIFORM && (opt->size % 8 || opt->per_row % 4 ||
        (int64_t)opt->per_row * 25 > (int64_t)opt->size * 4)) return false;
    return opt->per_row <= opt->size &&
           (int64_t)opt->size * opt->per_row <= CSR_MAX_NNZ;
}

#ifdef _WIN32
static LARGE_INTEGER frequency;

static double now(void) {
    LARGE_INTEGER ticks;
    if (!QueryPerformanceCounter(&ticks)) return NAN;
    return (double)ticks.QuadPart / (double)frequency.QuadPart;
}
#else
static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return NAN;
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
#endif

/* Scale the error budget by the absolute dot product terms, so that
   cancellation near zero does not turn a small error into a false alarm. */
static bool verify(const CsrMatrix *a, const float *x, const float *y,
                   double *max_error, double *checksum) {
    for (int i = 0; i < a->rows; ++i) {
        double ref = 0.0, scale = 0.0;
        for (int j = a->row_ptr[i]; j < a->row_ptr[i + 1]; ++j) {
            double term = (double)a->values[j] * x[a->col_ind[j]];
            ref += term;
            scale += fabs(term);
        }
        double error = fabs((double)y[i] - ref);
        if (!isfinite(y[i]) || !isfinite(ref) || error > 1e-6 + 1e-5 * scale) {
            fprintf(stderr, "Validation failed at row %d: result=%.9g reference=%.17g\n",
                    i, (double)y[i], ref);
            return false;
        }
        if (error > *max_error) *max_error = error;
        *checksum += (double)y[i] * (1 + i % 31);
    }
    return true;
}

static bool compare_serial(const CsrMatrix *a, const float *x, const float *y,
                           bool reordered, double *max_delta) {
    float *expected = malloc((size_t)a->rows * sizeof *expected);
    if (!expected) {
        fputs("Could not allocate serial reference.\n", stderr);
        return false;
    }
    spmv_csr(a->row_ptr, a->col_ind, a->values, a->rows, x, expected);
    for (int i = 0; i < a->rows; ++i) {
        double delta = fabs((double)y[i] - expected[i]);
        if (delta > *max_delta) *max_delta = delta;
        if (y[i] == expected[i]) continue;
        /* Two independently rounded sums, each allowed one FP64 error budget. */
        if (reordered && isfinite(expected[i]) && isfinite(y[i])) {
            double scale = 0.0;
            for (int j = a->row_ptr[i]; j < a->row_ptr[i + 1]; ++j)
                scale += fabs((double)a->values[j] * x[a->col_ind[j]]);
            if (delta <= 2.0 * (1e-6 + 1e-5 * scale)) continue;
        }
        fprintf(stderr, "Row %d differs: OpenMP=%.9g serial=%.9g\n",
                i, (double)y[i], (double)expected[i]);
        free(expected);
        return false;
    }
    free(expected);
    return true;
}

static bool run_batch(const CsrMatrix *a, const float *x, float *y,
                      const Options *opt, const int *cuts, const uint16_t *packed, int count) {
    int threads = opt->threads;
    if (!threads) {
        for (int i = 0; i < count; ++i)
            spmv_csr(a->row_ptr, a->col_ind, a->values, a->rows, x, y);
    } else {
        for (int i = 0; i < count; ++i) {
            int team;
            if (!opt->variant)
                team = spmv_balanced(a, x, y, threads, opt->schedule, opt->chunk, cuts, NULL);
            else if (opt->schedule == SPMV_NNZ)
                team = spmv_avx2_partitioned(a, x, y, threads, packed, cuts);
            else
                team = spmv_simd(a, x, y, threads, opt->avx2, packed);
            if (team != threads) {
                fprintf(stderr, "Requested %d threads, OpenMP supplied %d. Check OMP_THREAD_LIMIT.\n",
                        threads, team);
                return false;
            }
        }
    }
    return true;
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static bool benchmark(const CsrMatrix *a, const Options *opt) {
    bool ok = false;
    int cuts[MAX_TEAM + 1], work[MAX_TEAM];
    double partition_us = 0.0;
    double pack_ms = 0.0;
    uint16_t *packed = NULL;
    float *x = malloc((size_t)a->cols * sizeof *x);
    float *y = malloc((size_t)a->rows * sizeof *y);
    double *times = malloc((size_t)opt->samples * sizeof *times);
    if (!x || !y || !times) {
        fputs("Could not allocate vectors or timing samples.\n", stderr);
        goto cleanup;
    }

    /* Deterministic, non-constant input, independent of the matrix generator. */
    for (int i = 0; i < a->cols; ++i) {
        uint32_t bits = (uint32_t)i * UINT32_C(2654435761);
        x[i] = (float)(bits >> 8) / 8388608.0f - 1.0f;
    }
    for (int i = 0; i < a->rows; ++i) y[i] = NAN;
    if (opt->threads) omp_set_dynamic(0);
    if (opt->compact) {
        double start = now();
        packed = malloc((size_t)(a->nnz ? a->nnz : 1) * sizeof *packed);
        if (!packed || !spmv_pack_indices(a, packed)) {
            fputs("Could not pack column indices. Need at most 65536 columns.\n", stderr);
            goto cleanup;
        }
        pack_ms = (now() - start) * 1000.0;
        if (!isfinite(pack_ms) || pack_ms < 0.0) goto cleanup;
    }
    if (opt->schedule == SPMV_NNZ) {
        /* Estimate setup separately, then reuse the last plan in every call. */
        double start = now();
        for (int i = 0; i < PLAN_TRIALS; ++i)
            if (!spmv_make_cuts(a->row_ptr, a->rows, opt->threads, cuts)) goto cleanup;
        partition_us = (now() - start) * 1e6 / PLAN_TRIALS;
        if (!isfinite(partition_us) || partition_us < 0) goto cleanup;
    }
    if (!run_batch(a, x, y, opt, cuts, packed, opt->warmup)) goto cleanup;

    for (int s = 0; s < opt->samples; ++s) {
        double start = now();
        if (!run_batch(a, x, y, opt, cuts, packed, opt->repeat)) goto cleanup;
        double elapsed = now() - start;
        if (!isfinite(elapsed) || elapsed <= 0.0) {
            fputs("Invalid timer reading. Increase --repeat for tiny inputs.\n", stderr);
            goto cleanup;
        }
        times[s] = elapsed * 1000.0;
    }

    double max_error = 0.0, checksum = 0.0;
    if (!verify(a, x, y, &max_error, &checksum)) goto cleanup;
    double max_delta = 0.0;
    if (opt->threads && !compare_serial(a, x, y, opt->avx2, &max_delta)) goto cleanup;
    const char *kernel = opt->threads ? "openmp" : "serial";
    int team = opt->threads ? opt->threads : 1;
    const char *schedule = opt->threads ? schedules[opt->schedule] : "serial";
    const char *pattern = opt->path ? "file" : patterns[opt->pattern];
    /* A separate untimed invocation observes the per-worker loads. Dynamic
       assignment varies between calls, so these counts describe only this probe. */
    int vector_nnz = 0;
    if (opt->avx2)
        for (int i = 0; i < a->rows; ++i)
            vector_nnz += (a->row_ptr[i + 1] - a->row_ptr[i]) / 8 * 8;
    if (opt->threads && !opt->variant) {
        int used = spmv_balanced(a, x, y, team, opt->schedule, opt->chunk, cuts, work);
        if (used != team || !compare_serial(a, x, y, false, &max_delta)) {
            fputs("Worker load probe failed.\n", stderr);
            goto cleanup;
        }
        int64_t total = 0;
        for (int t = 0; t < team; ++t) total += work[t];
        if (total != a->nnz) {
            fputs("Worker loads do not sum to nnz.\n", stderr);
            goto cleanup;
        }
    } else if (!opt->threads) {
        work[0] = a->nnz;
    }
    const char *variant = opt->variant ? opt->variant : (opt->threads ? "scalar32" : "serial");
    if (opt->csv) {
        puts("rows,cols,nnz,warmup,repeat,sample,elapsed_ms,max_abs_error,checksum,kernel,threads,"
             "pattern,schedule,chunk,partition_us,probe_nnz,variant,pack_ms,vector_nnz,max_serial_diff");
        for (int i = 0; i < opt->samples; ++i) {
            printf("%d,%d,%d,%d,%d,%d,%.9f,%.12g,%.17g,%s,%d,%s,%s,%d,%.9f,",
                   a->rows, a->cols, a->nnz, opt->warmup, opt->repeat, i + 1,
                   times[i], max_error, checksum, kernel, team, pattern, schedule, opt->chunk,
                   partition_us);
            if (!opt->variant)
                for (int t = 0; t < team; ++t) printf("%s%d", t ? "|" : "", work[t]);
            printf(",%s,%.9f,%d,%.12g\n", variant, pack_ms, vector_nnz, max_delta);
        }
    } else {
        qsort(times, (size_t)opt->samples, sizeof *times, compare_double);
        double median = 0.5 * (times[(opt->samples - 1) / 2] +
                               times[opt->samples / 2]) / opt->repeat;
        printf("%s CSR FP32 | threads=%d | %d x %d | nnz=%d\n",
               opt->threads ? "OpenMP" : "Serial", team, a->rows, a->cols, a->nnz);
        if (opt->path) printf("File: %s\n", opt->path);
        else printf("Generated: pattern=%s mean_per_row=%d seed=%lu\n",
                    pattern, opt->per_row, (unsigned long)opt->seed);
        printf("Schedule=%s | chunk=%d | partition=%.4f us\n", schedule, opt->chunk, partition_us);
        if (opt->variant) {
            printf("Variant=%s | packing=%.6f ms | AVX2 entries=%d\n", variant, pack_ms, vector_nnz);
        } else {
            printf("Untimed worker nnz:");
            for (int t = 0; t < team; ++t) printf(" %d", work[t]);
            putchar('\n');
        }
        printf("Warmup=%d samples=%d repeat=%d\n", opt->warmup, opt->samples, opt->repeat);
        printf("Median: %.9f ms/call | %.4f GFLOP/s\n", median, 2.0 * a->nnz / (median * 1e6));
        printf("Validation: PASS | max_abs_error=%.6g | checksum=%.17g\n", max_error, checksum);
        if (opt->avx2) printf("Serial FP32 comparison: max_abs_diff=%.6g\n", max_delta);
        else if (opt->threads) puts("Serial FP32 comparison: exact match");
    }
    ok = true;
cleanup:
    free(packed);
    free(x);
    free(y);
    free(times);
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--has-avx2")) {
        puts(spmv_avx2_available() ? "yes" : "no");
        return 0;
    }
    Options opt = {.size = 65536, .per_row = 16, .seed = 2026,
                   .warmup = 5, .samples = 9, .repeat = 10};
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        usage(stdout);
        return 0;
    }
    if (!parse_options(argc, argv, &opt)) {
        usage(stderr);
        return 2;
    }
    if (opt.avx2 && !spmv_avx2_available()) {
        fputs("AVX2 is not supported by this build or CPU.\n", stderr);
        return 1;
    }
#ifdef _WIN32
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0) {
        fputs("High resolution timer unavailable.\n", stderr);
        return 1;
    }
#endif
    CsrMatrix a = {0};
    bool loaded = opt.path ? csr_load(&a, opt.path) :
        csr_generate_pattern(&a, opt.size, opt.size, opt.per_row, opt.seed, opt.pattern);
    if (!loaded) {
        fputs("Cannot load or generate CSR input. Check format, dimensions and memory.\n", stderr);
        return 1;
    }
    bool ok = benchmark(&a, &opt);
    csr_free(&a);
    return ok ? 0 : 1;
}
