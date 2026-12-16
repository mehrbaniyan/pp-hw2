#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Same arithmetic as Part B. Both buffers have fixed boundaries. */
static inline double update_cell(const double *old, size_t p, size_t C) {
    return 0.25 * (old[p-C] + old[p+C] + old[p-1] + old[p+1]);
}

static void initialize(double *a, size_t R, size_t C) {
    memset(a, 0, R*C*sizeof(*a));
    for (size_t j = 1; j < C-1; ++j) a[j] = 100.0;
}

/* Return the current grid after K swaps (also correct for odd K). */
static double *solve_serial(double *old, double *next, size_t R,
                            size_t C, size_t K) {
    for (size_t t = 0; t < K; ++t) {
        for (size_t i = 1; i < R-1; ++i) {
            for (size_t j = 1; j < C-1; ++j) {
                size_t p = i*C+j;
                next[p] = update_cell(old, p, C);
            }
        }
        double *tmp = old;
        old = next;
        next = tmp;
    }
    return old;
}

static int check_grid(const double *a, size_t R, size_t C, double *sum) {
    int ok = 1;
    *sum = 0.0;
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            double v = a[i*C+j];
            if (!isfinite(v) || v < -1e-10 || v > 100.0+1e-10) ok = 0;
            if (i == 0 || i == R-1 || j == 0 || j == C-1) {
                double expected = (i == 0 && j > 0 && j < C-1) ? 100.0 : 0.0;
                if (v != expected) ok = 0;
            }
            *sum += v;
        }
    }
    return ok;
}

static int write_grid(const char *path, const double *a, size_t R, size_t C) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 0; }
    int ok = 1;
    for (size_t i = 0; i < R && ok; ++i) {
        for (size_t j = 0; j < C; ++j) {
            if (fprintf(f, "%s%.17g", j ? "," : "", a[i*C+j]) < 0) { ok = 0; break; }
        }
        if (fputc('\n', f) == EOF) ok = 0;
    }
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static int parse_size(const char *s, size_t *out) {
    if (!s || !*s) return 0;
    for (const char *p = s; *p; ++p) if (*p < '0' || *p > '9') return 0;
    char *end;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || *end || v > SIZE_MAX) return 0;
    *out = (size_t)v;
    return 1;
}

int main(int argc, char **argv) {
    size_t R = 0, C = 0, K = 0;
    const char *dump = NULL;
    int have_k = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) {
            puts("Usage: heat --rows R --cols C --steps K [--dump FILE]");
            return 0;
        }
        if (i+1 >= argc) goto usage;
        const char *key = argv[i], *val = argv[++i];
        if (!strcmp(key, "--rows")) { if (!parse_size(val, &R)) goto usage; }
        else if (!strcmp(key, "--cols")) { if (!parse_size(val, &C)) goto usage; }
        else if (!strcmp(key, "--steps")) { if (!parse_size(val, &K)) goto usage; have_k = 1; }
        else if (!strcmp(key, "--dump")) dump = val;
        else goto usage;
    }
    if (R < 3 || C < 3 || !have_k || K == SIZE_MAX || R > SIZE_MAX/C || R*C > SIZE_MAX/sizeof(double)) goto usage;
    double *a = malloc(R*C*sizeof(*a)), *b = malloc(R*C*sizeof(*b));
    if (!a || !b) { fputs("Allocation failed\n", stderr); free(a); free(b); return 1; }
    initialize(a, R, C);
    initialize(b, R, C);
    /* Exclude initialization, validation and file output from timing. */
    double start = omp_get_wtime();
    double *current = solve_serial(a, b, R, C, K);
    double elapsed = omp_get_wtime() - start;
    double checksum;
    int ok = check_grid(current, R, C, &checksum);
    if (dump && !write_grid(dump, current, R, C)) ok = 0;
    printf("version=serial rows=%zu cols=%zu K_actual=%zu time_s=%.9f checksum=%.17g ok=%d\n",
           R, C, K, elapsed, checksum, ok);
    free(a); free(b);
    return ok ? 0 : 1;
usage:
    fputs("Usage: heat --rows R --cols C --steps K [--dump FILE]; R,C >= 3, K >= 0\n", stderr);
    return 2;
}
