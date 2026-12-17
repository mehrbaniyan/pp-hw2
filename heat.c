#include <errno.h>
#include <math.h>
#include <limits.h>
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

static double *solve_row(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok) {
    *actual = 0;
    *team_ok = 1;
    for (size_t t = 0; t < K; ++t) {
        int team = 0;
        #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(old, next, R, C, team)
        for (size_t i = 1; i < R-1; ++i) {
            if (i == 1) team = omp_get_num_threads();
            for (size_t j = 1; j < C-1; ++j) {
                size_t p = i*C+j;
                next[p] = update_cell(old, p, C);
            }
        }
        *actual = team;
        if (team != threads) *team_ok = 0;
        double *tmp = old;
        old = next;
        next = tmp;
    }
    return old;
}

static double *solve_persistent(double *old, double *next, size_t R, size_t C,
                                size_t K, int threads, int *actual, int *team_ok) {
    int team = 0;
    *actual = 0;
    *team_ok = 1;
    if (K == 0) return old;
    #pragma omp parallel num_threads(threads) default(none) shared(old, next, R, C, K, threads, team, actual, team_ok)
    {
        for (size_t t = 0; t < K; ++t) {
            #pragma omp for schedule(static)
            for (size_t i = 1; i < R-1; ++i) {
                if (i == 1) team = omp_get_num_threads();
                for (size_t j = 1; j < C-1; ++j) {
                    size_t p = i*C+j;
                    next[p] = update_cell(old, p, C);
                }
            }
            /* The for barrier completes the grid before the swap. */
            #pragma omp single
            {
                *actual = team;
                if (team != threads) *team_ok = 0;
                double *tmp = old;
                old = next;
                next = tmp;
            }
            /* The single barrier makes the new pointers visible to all. */
        }
    }
    return old;
}

static double *solve_persistent_explicit(double *old, double *next, size_t R, size_t C,
                                size_t K, int threads, int *actual, int *team_ok) {
    int team = 0;
    *actual = 0;
    *team_ok = 1;
    if (K == 0) return old;
    #pragma omp parallel num_threads(threads) default(none) shared(old, next, R, C, K, threads, team, actual, team_ok)
    {
        for (size_t t = 0; t < K; ++t) {
            #pragma omp for schedule(static) nowait
            for (size_t i = 1; i < R-1; ++i) {
                if (i == 1) team = omp_get_num_threads();
                for (size_t j = 1; j < C-1; ++j) {
                    size_t p = i*C+j;
                    next[p] = update_cell(old, p, C);
                }
            }
            /* Finish all writes before any thread swaps the buffers. */
            #pragma omp barrier
            #pragma omp single
            {
                *actual = team;
                if (team != threads) *team_ok = 0;
                double *tmp = old;
                old = next;
                next = tmp;
            }
            /* The single barrier makes the new pointers visible to all. */
        }
    }
    return old;
}

static double *solve_scheduled(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok) {
    *actual = 0;
    *team_ok = 1;
    for (size_t t = 0; t < K; ++t) {
        int team = 0;
        #pragma omp parallel for schedule(runtime) num_threads(threads) default(none) shared(old, next, R, C, team)
        for (size_t i = 1; i < R-1; ++i) {
            if (i == 1) team = omp_get_num_threads();
            for (size_t j = 1; j < C-1; ++j) {
                size_t p = i*C+j;
                next[p] = update_cell(old, p, C);
            }
        }
        *actual = team;
        if (team != threads) *team_ok = 0;
        double *tmp = old;
        old = next;
        next = tmp;
    }
    return old;
}

static double *solve_column(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok) {
    *actual = 0;
    *team_ok = 1;
    for (size_t t = 0; t < K; ++t) {
        int team = 0;
        #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(old, next, R, C, team)
        for (size_t j = 1; j < C-1; ++j) {
            if (j == 1) team = omp_get_num_threads();
            for (size_t i = 1; i < R-1; ++i) {
                size_t p = i*C+j;
                next[p] = update_cell(old, p, C);
            }
        }
        *actual = team;
        if (team != threads) *team_ok = 0;
        double *tmp = old;
        old = next;
        next = tmp;
    }
    return old;
}

static double *solve_tiled(double *old, double *next, size_t R, size_t C,
                           size_t K, int threads, size_t B, int *actual, int *team_ok) {
    size_t nr = (R-3)/B + 1, nc = (C-3)/B + 1;
    size_t nt = nr*nc;
    *actual = 0;
    *team_ok = 1;
    for (size_t t = 0; t < K; ++t) {
        int team = 0;
        #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(old, next, R, C, B, nc, nt, team)
        for (size_t id = 0; id < nt; ++id) {
            if (id == 0) team = omp_get_num_threads();
            size_t i0 = 1 + (id/nc)*B;
            size_t j0 = 1 + (id%nc)*B;
            size_t i1 = i0 + B < R-1 ? i0 + B : R-1;
            size_t j1 = j0 + B < C-1 ? j0 + B : C-1;
            for (size_t i = i0; i < i1; ++i) {
                for (size_t j = j0; j < j1; ++j) {
                    size_t p = i*C+j;
                    next[p] = update_cell(old, p, C);
                }
            }
        }
        *actual = team;
        if (team != threads) *team_ok = 0;
        double *tmp = old;
        old = next;
        next = tmp;
    }
    return old;
}

static double compare_grids(const double *a, const double *b, size_t count) {
    double error = 0.0;
    for (size_t p = 0; p < count; ++p) {
        if (!isfinite(a[p]) || !isfinite(b[p])) return INFINITY;
        double d = fabs(a[p] - b[p]);
        if (d > error) error = d;
    }
    return error;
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

static int parse_schedule(const char *s, omp_sched_t *kind, int *chunk,
                          const char **name) {
    if (!strcmp(s, "static")) { *kind = omp_sched_static; *chunk = 0; *name = "static"; }
    else if (!strcmp(s, "static,1")) { *kind = omp_sched_static; *chunk = 1; *name = "static"; }
    else if (!strcmp(s, "dynamic,1")) { *kind = omp_sched_dynamic; *chunk = 1; *name = "dynamic"; }
    else if (!strcmp(s, "dynamic,16")) { *kind = omp_sched_dynamic; *chunk = 16; *name = "dynamic"; }
    else if (!strcmp(s, "guided,1")) { *kind = omp_sched_guided; *chunk = 1; *name = "guided"; }
    else return 0;
    return 1;
}

static void usage(FILE *f) {
    fputs("Usage: heat --rows R --cols C --steps K [--version serial|row|column|tiled|persistent|persistent_explicit]\n"
          "       [--threads N] [--tile 16|32|64] [--repeat M] [--dump FILE] [--profile]\n"
          "       [--schedule static|static,1|dynamic,1|dynamic,16|guided,1]\n", f);
}

int main(int argc, char **argv) {
    size_t R = 0, C = 0, K = 0, threads = 1, repeat = 1, tile = 0;
    const char *dump = NULL, *version = "serial";
    int have_k = 0, profile = 0;
    const char *schedule = NULL, *schedule_name = "static";
    omp_sched_t schedule_kind = omp_sched_static;
    int chunk = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) { usage(stdout); return 0; }
        if (!strcmp(argv[i], "--profile")) { profile = 1; continue; }
        if (i+1 >= argc) goto invalid;
        const char *key = argv[i], *val = argv[++i];
        if (!strcmp(key, "--rows")) { if (!parse_size(val, &R)) goto invalid; }
        else if (!strcmp(key, "--cols")) { if (!parse_size(val, &C)) goto invalid; }
        else if (!strcmp(key, "--steps")) { if (!parse_size(val, &K)) goto invalid; have_k = 1; }
        else if (!strcmp(key, "--threads")) { if (!parse_size(val, &threads)) goto invalid; }
        else if (!strcmp(key, "--repeat")) { if (!parse_size(val, &repeat)) goto invalid; }
        else if (!strcmp(key, "--tile")) { if (!parse_size(val, &tile) || !tile) goto invalid; }
        else if (!strcmp(key, "--version")) version = val;
        else if (!strcmp(key, "--dump")) dump = val;
        else if (!strcmp(key, "--schedule")) schedule = val;
        else goto invalid;
    }
    int serial = !strcmp(version, "serial");
    int tiled = !strcmp(version, "tiled");
    if ((tiled && tile != 16 && tile != 32 && tile != 64) || (!tiled && tile)) goto invalid;
    if ((!serial && !tiled && strcmp(version, "row") && strcmp(version, "column") && strcmp(version, "persistent") && strcmp(version, "persistent_explicit")) || (serial && threads != 1) ||
        !threads || threads > INT_MAX || !repeat || repeat == SIZE_MAX ||
        R < 3 || C < 3 || !have_k || K == SIZE_MAX || R > SIZE_MAX/C ||
        R*C > SIZE_MAX/sizeof(double)) goto invalid;
    if (schedule && (strcmp(version, "row") ||
                     !parse_schedule(schedule, &schedule_kind, &chunk, &schedule_name)))
        goto invalid;
    size_t bytes = R*C*sizeof(double);
    double *a = malloc(bytes), *b = malloc(bytes);
    double *ra = NULL, *rb = NULL, *reference = NULL;
    if (!profile) { ra = malloc(bytes); rb = malloc(bytes); }
    if (!a || !b || (!profile && (!ra || !rb))) {
        fputs("Allocation failed\n", stderr);
        free(a); free(b); free(ra); free(rb); return 1;
    }
    if (!serial) omp_set_dynamic(0);
    if (schedule) omp_set_schedule(schedule_kind, chunk);
    int ok = 1, actual = 1;
    double checksum = 0.0, max_error = 0.0, total = 0.0;
    double *current = NULL;
    if (ra) {
        initialize(ra, R, C); initialize(rb, R, C);
        reference = solve_serial(ra, rb, R, C, K);
        double ref_sum;
        if (!check_grid(reference, R, C, &ref_sum)) ok = 0;
    }
    for (size_t r = 0; r < repeat; ++r) {
        initialize(a, R, C); initialize(b, R, C);
        int team_ok = 1;
        double start = omp_get_wtime();
        if (serial) current = solve_serial(a, b, R, C, K);
        else if (schedule)
            current = solve_scheduled(a, b, R, C, K, (int)threads, &actual, &team_ok);
        else if (!strcmp(version, "row"))
            current = solve_row(a, b, R, C, K, (int)threads, &actual, &team_ok);
        else if (!strcmp(version, "persistent"))
            current = solve_persistent(a, b, R, C, K, (int)threads, &actual, &team_ok);
        else if (!strcmp(version, "persistent_explicit"))
            current = solve_persistent_explicit(a, b, R, C, K, (int)threads, &actual, &team_ok);
        else if (tiled)
            current = solve_tiled(a, b, R, C, K, (int)threads, tile, &actual, &team_ok);
        else current = solve_column(a, b, R, C, K, (int)threads, &actual, &team_ok);
        total += omp_get_wtime() - start;
        if (!check_grid(current, R, C, &checksum) || !team_ok) ok = 0;
        if (reference) {
            double error = compare_grids(current, reference, R*C);
            if (error > max_error) max_error = error;
            if (error > 1e-10) ok = 0;
        }
    }
    if (dump && !write_grid(dump, current, R, C)) ok = 0;
    printf("version=%s rows=%zu cols=%zu K_actual=%zu N_requested=%zu N_actual=%d "
           "repeat=%zu time_s=%.9f checksum=%.17g max_error=",
           version, R, C, K, threads, actual, repeat, total/repeat, checksum);
    if (reference) printf("%.17g", max_error);
    else printf("NA");
    printf(" ok=%d schedule=%s chunk=", ok, serial ? "NA" : schedule_name);
    if (chunk) printf("%d", chunk);
    else printf("NA");
    if (tiled) printf(" tile=%zu", tile);
    putchar('\n');
    free(a); free(b); free(ra); free(rb);
    return ok ? 0 : 1;
invalid:
    usage(stderr);
    return 2;
}
