#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINE 64
#define DOUBLES_PER_LINE (LINE / sizeof(double))

static int parse_size(const char *s, size_t *n) {
    char *end;
    if (*s < '0' || *s > '9') return 0;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || *end || !v || v > SIZE_MAX) return 0;
    *n = (size_t)v;
    return 1;
}

static void initialize(double *a, size_t R, size_t C, size_t pitch) {
    memset(a, 0, R*pitch*sizeof(*a));
    for (size_t j = 1; j < C-1; ++j) a[j] = 100.0;
}

static inline double update(const double *a, size_t p, size_t pitch) {
    return 0.25 * (a[p-pitch] + a[p+pitch] + a[p-1] + a[p+1]);
}

/* The serial reference uses a compact row-major array. */
static double *serial(double *a, double *b, size_t R, size_t C, size_t K) {
    for (size_t t = 0; t < K; ++t) {
        for (size_t i = 1; i < R-1; ++i)
            for (size_t j = 1; j < C-1; ++j)
                b[i*C+j] = update(a, i*C+j, C);
        double *tmp = a;
        a = b;
        b = tmp;
    }
    return a;
}

/* Same partition and loop order for both memory layouts. */
static double *column_blocks(double *a, double *b, size_t R, size_t C,
                             size_t pitch, size_t K, int N, int *actual) {
    #pragma omp parallel num_threads(N) default(none) shared(a,b,R,C,pitch,K,actual)
    {
        int tid = omp_get_thread_num();
        int team = omp_get_num_threads();
        #pragma omp single
        *actual = team;
        size_t width = C-2;
        size_t begin = 1 + width*(size_t)tid/(size_t)team;
        size_t end = 1 + width*(size_t)(tid+1)/(size_t)team;
        for (size_t t = 0; t < K; ++t) {
            for (size_t i = 1; i < R-1; ++i)
                for (size_t j = begin; j < end; ++j)
                    b[i*pitch+j] = update(a, i*pitch+j, pitch);
            #pragma omp barrier
            #pragma omp single
            {
                double *tmp = a;
                a = b;
                b = tmp;
            }
        }
    }
    return a;
}

static size_t shared_lines(const double *a, size_t C, size_t N) {
    size_t count = 0, width = (C-2)/N;
    for (size_t t = 1; t < N; ++t) {
        const double *first = a + 1 + t*width;
        if ((uintptr_t)(first-1)/LINE == (uintptr_t)first/LINE) ++count;
    }
    return count;
}

int main(int argc, char **argv) {
    size_t R, C, K, N, repeat;
    if (argc != 7 || (strcmp(argv[1], "aligned") && strcmp(argv[1], "split")) ||
        !parse_size(argv[2], &R) || !parse_size(argv[3], &C) ||
        !parse_size(argv[4], &K) || !parse_size(argv[5], &N) ||
        !parse_size(argv[6], &repeat) || R < 3 || C < 3 || N > INT_MAX ||
        C > SIZE_MAX-DOUBLES_PER_LINE ||
        (C-2)%N || ((C-2)/N)%DOUBLES_PER_LINE ||
        K == SIZE_MAX || repeat == SIZE_MAX) {
        fprintf(stderr, "Usage: false_sharing aligned|split R C K N repeat\n"
                        "Interior column count must be divisible into N blocks of whole cache lines.\n");
        return 2;
    }
    size_t pitch = (C+DOUBLES_PER_LINE-1)/DOUBLES_PER_LINE*DOUBLES_PER_LINE;
    if (R > (SIZE_MAX/sizeof(double)-DOUBLES_PER_LINE)/pitch) {
        fputs("Grid too large\n", stderr);
        return 2;
    }
    size_t bytes = (R*pitch+DOUBLES_PER_LINE)*sizeof(double);
    double *storage_a = aligned_alloc(LINE, bytes);
    double *storage_b = aligned_alloc(LINE, bytes);
    double *ra = malloc(R*C*sizeof(*ra)), *rb = malloc(R*C*sizeof(*rb));
    if (!storage_a || !storage_b || !ra || !rb) {
        fputs("Allocation failed\n", stderr);
        free(storage_a); free(storage_b); free(ra); free(rb);
        return 1;
    }
    /* First interior column begins at byte 0 or byte 32 in a cache line. */
    size_t offset = !strcmp(argv[1], "aligned") ? DOUBLES_PER_LINE-1 : DOUBLES_PER_LINE/2-1;
    double *a = storage_a+offset, *b = storage_b+offset;
    size_t alignment = (uintptr_t)(a+1)%LINE;
    size_t shared = shared_lines(a, C, N);
    int ok = alignment == (!strcmp(argv[1], "aligned") ? 0 : LINE/2)
             && (uintptr_t)(b+1)%LINE == alignment
             && shared == shared_lines(b, C, N)
             && shared == (!strcmp(argv[1], "aligned") ? 0 : N-1);
    initialize(ra, R, C, C);
    initialize(rb, R, C, C);
    const double *ref = serial(ra, rb, R, C, K);
    double total = 0, max_error = 0, checksum = 0;
    int actual = 0;
    omp_set_dynamic(0);
    for (size_t r = 0; r < repeat; ++r) {
        initialize(a, R, C, pitch);
        initialize(b, R, C, pitch);
        double start = omp_get_wtime();
        const double *current = column_blocks(a, b, R, C, pitch, K, (int)N, &actual);
        total += omp_get_wtime()-start;
        if (actual != (int)N) ok = 0;
        checksum = 0;
        for (size_t i = 0; i < R; ++i)
            for (size_t j = 0; j < C; ++j) {
                double value = current[i*pitch+j];
                double error = fabs(value-ref[i*C+j]);
                if (!isfinite(value) || !isfinite(error) || error > 1e-10) ok = 0;
                if (error > max_error) max_error = error;
                checksum += value;
            }
    }
    printf("layout=%s rows=%zu cols=%zu K=%zu N_requested=%zu N_actual=%d "
           "repeat=%zu pitch=%zu block_cols=%zu alignment_bytes=%zu "
           "shared_lines_per_row=%zu time_s=%.12f checksum=%.17g max_error=%.17g ok=%d\n",
           argv[1], R, C, K, N, actual, repeat, pitch, (C-2)/N, alignment,
           shared, total/repeat, checksum, max_error, ok);
    free(storage_a); free(storage_b); free(ra); free(rb);
    return ok ? 0 : 1;
}
