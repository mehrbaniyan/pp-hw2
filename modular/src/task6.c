#include "diagnostics.h"
#include "heat.h"
#include "grid.h"
#include "common.h"
#include "validation.h"
#include <math.h>
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double compute_average(const double *current, size_t R, size_t C) {
    double sum = 0.0;
    for (size_t i = 1; i < R-1; ++i)
        for (size_t j = 1; j < C-1; ++j)
            sum += current[i*C+j];
    return sum / ((R-2)*(C-2));
}

static double compute_max(const double *current, size_t R, size_t C) {
    double max_temp = 0.0;
    for (size_t i = 1; i < R-1; ++i)
        for (size_t j = 1; j < C-1; ++j)
            if (current[i*C+j] > max_temp) max_temp = current[i*C+j];
    return max_temp;
}

static double compute_total_change(const double *previous, const double *current,
                                   size_t R, size_t C) {
    double change = 0.0;
    for (size_t i = 1; i < R-1; ++i)
        for (size_t j = 1; j < C-1; ++j) {
            size_t p = i*C+j;
            change += fabs(current[p] - previous[p]);
        }
    return change;
}

static Statistics stats_serial(const double *previous, const double *current,
                               size_t R, size_t C, int threads, int *actual, int *team_ok) {
    (void)threads;
    *actual = 1;
    *team_ok = 1;
    Statistics s;
    s.avg = compute_average(current, R, C);
    s.max_temp = compute_max(current, R, C);
    s.total_change = compute_total_change(previous, current, R, C);
    return s;
}

static double parallel_average(const double *current, size_t R, size_t C,
                               int threads, int *team) {
    double sum = 0.0;
    #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(current, R, C, team) reduction(+:sum)
    for (size_t i = 1; i < R-1; ++i) {
        if (i == 1) *team = omp_get_num_threads();
        for (size_t j = 1; j < C-1; ++j)
            sum += current[i*C+j];
    }
    return sum / ((R-2)*(C-2));
}

static double parallel_max(const double *current, size_t R, size_t C,
                           int threads, int *team) {
    double max_temp = 0.0;
    #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(current, R, C, team) reduction(max:max_temp)
    for (size_t i = 1; i < R-1; ++i) {
        if (i == 1) *team = omp_get_num_threads();
        for (size_t j = 1; j < C-1; ++j)
            if (current[i*C+j] > max_temp) max_temp = current[i*C+j];
    }
    return max_temp;
}

static double parallel_total_change(const double *previous, const double *current,
                                    size_t R, size_t C, int threads, int *team) {
    double change = 0.0;
    #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(previous, current, R, C, team) reduction(+:change)
    for (size_t i = 1; i < R-1; ++i) {
        if (i == 1) *team = omp_get_num_threads();
        for (size_t j = 1; j < C-1; ++j) {
            size_t p = i*C+j;
            change += fabs(current[p] - previous[p]);
        }
    }
    return change;
}

static Statistics stats_data(const double *previous, const double *current,
                             size_t R, size_t C, int threads, int *actual, int *team_ok) {
    int a = 0, m = 0, d = 0;
    Statistics s;
    s.avg = parallel_average(current, R, C, threads, &a);
    s.max_temp = parallel_max(current, R, C, threads, &m);
    s.total_change = parallel_total_change(previous, current, R, C, threads, &d);
    *actual = a;
    *team_ok = a == threads && m == threads && d == threads;
    return s;
}

static Statistics stats_sections(const double *previous, const double *current,
                                 size_t R, size_t C, int threads, int *actual, int *team_ok) {
    Statistics s;
    int team = 0;
    /* Each section writes its own result, and both input grids are read-only. */
    #pragma omp parallel sections num_threads(threads) default(none) shared(previous, current, R, C, s, team)
    {
        #pragma omp section
        {
            team = omp_get_num_threads();
            s.avg = compute_average(current, R, C);
        }
        #pragma omp section
        {
            s.max_temp = compute_max(current, R, C);
        }
        #pragma omp section
        {
            s.total_change = compute_total_change(previous, current, R, C);
        }
    }
    /* The implicit join completes all three results before returning. */
    *actual = team;
    *team_ok = team == threads;
    return s;
}

typedef struct {
    int thread;
    double elapsed;
} SectionTiming;

/* Separate run only: never called by the normal diagnostic timer. */
static Statistics stats_sections_trace(const double *previous, const double *current,
                                       size_t R, size_t C, int threads, int *actual,
                                       int *team_ok, SectionTiming trace[3]) {
    Statistics s;
    int team = 0;
    #pragma omp parallel sections num_threads(threads) default(none) shared(previous, current, R, C, s, team, trace)
    {
        #pragma omp section
        {
            team = omp_get_num_threads();
            trace[0].thread = omp_get_thread_num();
            double start = omp_get_wtime();
            s.avg = compute_average(current, R, C);
            trace[0].elapsed = omp_get_wtime() - start;
        }
        #pragma omp section
        {
            trace[1].thread = omp_get_thread_num();
            double start = omp_get_wtime();
            s.max_temp = compute_max(current, R, C);
            trace[1].elapsed = omp_get_wtime() - start;
        }
        #pragma omp section
        {
            trace[2].thread = omp_get_thread_num();
            double start = omp_get_wtime();
            s.total_change = compute_total_change(previous, current, R, C);
            trace[2].elapsed = omp_get_wtime() - start;
        }
    }
    *actual = team;
    *team_ok = team == threads;
    return s;
}

static int close_stat(double value, double reference) {
    return isfinite(value) && isfinite(reference) &&
           fabs(value-reference) <= 1e-10*fmax(1.0, fabs(reference));
}

static int check_stats(Statistics s, Statistics ref) {
    return close_stat(s.avg, ref.avg) && close_stat(s.max_temp, ref.max_temp) &&
           close_stat(s.total_change, ref.total_change);
}

/* Both arrays are initialized before the same serial simulation of 100 steps. */
static void diagnostic_grids(double *a, double *b, size_t R, size_t C,
                             double **previous, double **current) {
    initialize(a, R, C);
    initialize(b, R, C);
    *current = solve_serial(a, b, R, C, 100);
    *previous = *current == a ? b : a;
}

/* Native binary input is temporary and only used on the same machine.
   It stores dimensions, reference statistics, then grids 99 and 100. */
static int write_stats_input(const char *path, const double *previous,
                             const double *current, size_t R, size_t C, Statistics ref) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 0; }
    size_t dims[] = {R, C};
    double values[] = {ref.avg, ref.max_temp, ref.total_change};
    int ok = fwrite(dims, sizeof(*dims), 2, f) == 2 &&
             fwrite(values, sizeof(*values), 3, f) == 3 &&
             fwrite(previous, sizeof(*previous), R*C, f) == R*C &&
             fwrite(current, sizeof(*current), R*C, f) == R*C;
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static int read_stats_input(const char *path, double *previous, double *current,
                            size_t R, size_t C, Statistics *ref) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    size_t dims[2];
    double values[3];
    int ok = fread(dims, sizeof(*dims), 2, f) == 2 &&
             dims[0] == R && dims[1] == C &&
             fread(values, sizeof(*values), 3, f) == 3 &&
             fread(previous, sizeof(*previous), R*C, f) == R*C &&
             fread(current, sizeof(*current), R*C, f) == R*C &&
             fgetc(f) == EOF && !ferror(f);
    if (fclose(f) != 0) ok = 0;
    if (ok) {
        *ref = (Statistics){values[0], values[1], values[2]};
        ok = isfinite(ref->avg) && isfinite(ref->max_temp) && isfinite(ref->total_change);
    }
    return ok;
}

typedef Statistics (*DiagnosticFn)(const double *, const double *, size_t, size_t,
                                   int, int *, int *);
static volatile double stats_sink;

static void diagnostic_usage(FILE *f) {
    fputs("Usage: heat --diagnostic --rows R --cols C --version serial|data|sections|fused\n"
          "       [--threads N] [--repeat M] [--instrument]\n"
          "       [--profile --input FILE]\n"
          "       heat --diagnostic --rows R --cols C --prepare FILE\n", f);
}

int diagnostic_main(int argc, char **argv) {
    size_t R = 0, C = 0, threads = 1, repeat = 1;
    const char *version = "serial", *prepare = NULL, *input = NULL;
    int profile = 0, instrument = 0;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) { diagnostic_usage(stdout); return 0; }
        if (!strcmp(argv[i], "--instrument")) { instrument = 1; continue; }
        if (!strcmp(argv[i], "--profile")) { profile = 1; continue; }
        if (i+1 >= argc) goto invalid;
        const char *key = argv[i], *value = argv[++i];
        if (!strcmp(key, "--rows")) { if (!parse_size(value, &R)) goto invalid; }
        else if (!strcmp(key, "--cols")) { if (!parse_size(value, &C)) goto invalid; }
        else if (!strcmp(key, "--threads")) { if (!parse_size(value, &threads)) goto invalid; }
        else if (!strcmp(key, "--repeat")) { if (!parse_size(value, &repeat)) goto invalid; }
        else if (!strcmp(key, "--version")) version = value;
        else if (!strcmp(key, "--prepare")) prepare = value;
        else if (!strcmp(key, "--input")) input = value;
        else goto invalid;
    }
    /* Volatile dispatch prevents the identical repeated serial operation
       from being hoisted or discarded by the optimizer. */
    DiagnosticFn volatile execute;
    if (!strcmp(version, "serial")) execute = stats_serial;
    else if (!strcmp(version, "data")) execute = stats_data;
    else if (!strcmp(version, "sections")) execute = stats_sections;
    else if (!strcmp(version, "fused")) execute = stats_fused;
    else goto invalid;
    if (R < 3 || C < 3 || R > SIZE_MAX/C || R*C > SIZE_MAX/sizeof(double) ||
        !threads || threads > INT_MAX || !repeat || repeat == SIZE_MAX ||
        (!strcmp(version, "serial") && threads != 1) ||
        (profile != (input != NULL)) ||
        (prepare && (input || instrument || profile || repeat != 1 || strcmp(version, "serial"))) ||
        (instrument && (profile || repeat != 1 || strcmp(version, "sections"))))
        goto invalid;
    double *a = malloc(R*C*sizeof(*a)), *b = malloc(R*C*sizeof(*b));
    if (!a || !b) {
        fputs("Allocation failed\n", stderr);
        free(a); free(b); return 1;
    }
    double *previous = a, *current = b;
    Statistics ref;
    if (profile) {
        /* No heat solve or reference diagnostic in the profiled process. */
        if (!read_stats_input(input, previous, current, R, C, &ref)) {
            fputs("Invalid diagnostic input\n", stderr);
            free(a); free(b); return 1;
        }
    } else {
        diagnostic_grids(a, b, R, C, &previous, &current);
        int actual, team_ok;
        ref = stats_serial(previous, current, R, C, 1, &actual, &team_ok);
    }
    double previous_sum, current_sum;
    int ok = check_grid(previous, R, C, &previous_sum) &&
             check_grid(current, R, C, &current_sum);
    if (prepare) {
        ok = ok && check_stats(ref, ref) &&
             write_stats_input(prepare, previous, current, R, C, ref);
        printf("rows=%zu cols=%zu avg=%.17g max_temp=%.17g total_change=%.17g ok=%d\n",
               R, C, ref.avg, ref.max_temp, ref.total_change, ok);
        free(a); free(b); return ok ? 0 : 1;
    }
    omp_set_dynamic(0);
    int actual = 0, team_ok = 0;
    double total = 0.0;
    Statistics result = {0, 0, 0};
    SectionTiming trace[3];
    for (size_t i = 0; i < repeat; ++i) {
        double start = omp_get_wtime();
        if (instrument)
            result = stats_sections_trace(previous, current, R, C, (int)threads, &actual, &team_ok, trace);
        else
            result = execute(previous, current, R, C, (int)threads, &actual, &team_ok);
        total += omp_get_wtime() - start;
        stats_sink = result.avg + result.max_temp + result.total_change;
        if (!team_ok || actual != (int)threads || !check_stats(result, ref)) ok = 0;
    }
    printf("version=%s rows=%zu cols=%zu N_requested=%zu N_actual=%d repeat=%zu "
           "time_s=%.12f avg=%.17g max_temp=%.17g total_change=%.17g ok=%d\n",
           version, R, C, threads, actual, repeat, total/repeat, result.avg,
           result.max_temp, result.total_change, ok);
    if (instrument) {
        const char *names[] = {"average", "max", "total_change"};
        for (int i = 0; i < 3; ++i)
            printf("section=%s thread=%d elapsed_s=%.12f\n",
                   names[i], trace[i].thread, trace[i].elapsed);
    }
    free(a); free(b);
    return ok ? 0 : 1;
invalid:
    diagnostic_usage(stderr);
    return 2;
}
