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
/* Task 1a: Sequential Jacobi solver. */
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

/* Task 1b: Basic OpenMP row solver (also the Task 2 baseline). */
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

/* Task 3a: Persistent parallel region with implicit barriers. */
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

/* Rule fixed using the break-even measurements, before the held-out sweep. */
/* Task 5c: Adaptive execution using the frozen threshold. */
#include "adaptive_rule.h"

static double *solve_adaptive(double *old, double *next, size_t R, size_t C,
                              size_t K, int threads, int *actual, int *team_ok,
                              const char **selected) {
    const size_t threshold = ADAPTIVE_GRID;
    if (threads == 1 || K == 0 || threshold == 0 || R*C < threshold*threshold) {
        *selected = "serial";
        *actual = 1;
        *team_ok = 1;
        return solve_serial(old, next, R, C, K);
    }
    *selected = "persistent";
    return solve_persistent(old, next, R, C, K, threads, actual, team_ok);
}

/* Task 3b: Persistent region with explicit barriers. */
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

/* Task 2: Runtime scheduling. */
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

/* Task 2: Column-major loop ordering. */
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

/* Task 2: Spatial tiling. */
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

/* Task 4: Serial convergence reference. */
static double *solve_serial_convergence(double *old, double *next, size_t R,
                                        size_t C, size_t K, double tol,
                                        size_t *steps, double *final_residual,
                                        double *history) {
    for (size_t t = 0; t < K; ++t) {
        double residual = 0.0;
        for (size_t i = 1; i < R-1; ++i) {
            for (size_t j = 1; j < C-1; ++j) {
                size_t p = i*C+j;
                next[p] = update_cell(old, p, C);
                double change = fabs(next[p] - old[p]);
                if (change > residual) residual = change;
            }
        }
        double *tmp = old;
        old = next;
        next = tmp;
        *steps = t+1;
        *final_residual = residual;
        if (history) history[t] = residual;
        if (residual <= tol) break;
    }
    return old;
}

/* Task 4: Convergence with a critical section. */
static double *solve_critical(double *old, double *next, size_t R, size_t C,
                              size_t K, double tol, int threads, int *actual,
                              int *team_ok, size_t *steps, double *final_residual,
                              double *history) {
    double residual = 0.0;
    int stop = 0;
    #pragma omp parallel num_threads(threads) default(none) shared(old, next, R, C, K, tol, threads, actual, team_ok, steps, final_residual, history, residual, stop)
    {
        for (size_t t = 0; t < K; ++t) {
            #pragma omp single
            {
                *actual = omp_get_num_threads();
                if (*actual != threads) *team_ok = 0;
                residual = 0.0;
            }
            double local_max = 0.0;
            #pragma omp for schedule(static) nowait
            for (size_t i = 1; i < R-1; ++i) {
                for (size_t j = 1; j < C-1; ++j) {
                    size_t p = i*C+j;
                    next[p] = update_cell(old, p, C);
                    double change = fabs(next[p] - old[p]);
                    if (change > local_max) local_max = change;
                }
            }
            #pragma omp critical
            {
                if (local_max > residual) residual = local_max;
            }
            /* All threads must finish their writes and merges. */
            #pragma omp barrier
            #pragma omp single
            {
                double *tmp = old;
                old = next;
                next = tmp;
                *steps = t+1;
                *final_residual = residual;
                if (history) history[t] = residual;
                stop = (residual <= tol);
            }
            /* The single barrier publishes both the swap and the decision. */
            if (stop) break;
        }
    }
    return old;
}

/* Task 4: Convergence with max reduction. */
static double *solve_reduction(double *old, double *next, size_t R, size_t C,
                               size_t K, double tol, int threads, int *actual,
                               int *team_ok, size_t *steps, double *final_residual,
                               double *history) {
    double residual = 0.0;
    int stop = 0;
    #pragma omp parallel num_threads(threads) default(none) shared(old, next, R, C, K, tol, threads, actual, team_ok, steps, final_residual, history, residual, stop)
    {
        for (size_t t = 0; t < K; ++t) {
            #pragma omp single
            {
                *actual = omp_get_num_threads();
                if (*actual != threads) *team_ok = 0;
                residual = 0.0;
            }
            #pragma omp for schedule(static) reduction(max:residual)
            for (size_t i = 1; i < R-1; ++i) {
                for (size_t j = 1; j < C-1; ++j) {
                    size_t p = i*C+j;
                    next[p] = update_cell(old, p, C);
                    double change = fabs(next[p] - old[p]);
                    if (change > residual) residual = change;
                }
            }
            /* The for barrier completes the writes and the reduction. */
            #pragma omp single
            {
                double *tmp = old;
                old = next;
                next = tmp;
                *steps = t+1;
                *final_residual = residual;
                if (history) history[t] = residual;
                stop = (residual <= tol);
            }
            if (stop) break;
        }
    }
    return old;
}

/* Shared correctness checks for the heat solvers. */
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

/* Shared grid output and residual history. */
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

static int write_history(const char *path, const double *history, size_t steps) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 0; }
    int ok = (fprintf(f, "step,residual\n") >= 0);
    for (size_t t = 0; t < steps && ok; ++t)
        if (fprintf(f, "%zu,%.17g\n", t+1, history[t]) < 0) ok = 0;
    if (fclose(f) != 0) ok = 0;
    return ok;
}

/* Shared command-line parsing. */
static int parse_tol(const char *s, double *out) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end || !isfinite(v) || v <= 0.0) return 0;
    *out = v;
    return 1;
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

/* Task 6: three separate read-only passes over the interior. */
typedef struct {
    double avg, max_temp, total_change;
} Statistics;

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

/* Task 6: Serial diagnostics. */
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

/* Task 6: Data-parallel diagnostic passes. */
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

/* Bonus: compute all three diagnostics in one read-only pass. */
/* Task 6 bonus: Fused diagnostics. */
static Statistics stats_fused(const double *previous, const double *current,
                              size_t R, size_t C, int threads, int *actual, int *team_ok) {
    double sum = 0.0, max_temp = 0.0, change = 0.0;
    int team = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) default(none) shared(previous, current, R, C, team) reduction(+:sum,change) reduction(max:max_temp)
    for (size_t i = 1; i < R-1; ++i) {
        if (i == 1) team = omp_get_num_threads();
        for (size_t j = 1; j < C-1; ++j) {
            size_t p = i*C+j;
            double temp = current[p];
            sum += temp;
            if (temp > max_temp) max_temp = temp;
            change += fabs(temp-previous[p]);
        }
    }
    *actual = team;
    *team_ok = team == threads;
    Statistics s = {sum / ((R-2)*(C-2)), max_temp, change};
    return s;
}

/* Task 6: Functional parallelism using OpenMP sections. */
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

/* Task 6: Section timing instrumentation. */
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

/* Task 6: Diagnostic correctness checks. */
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

/* Task 6: Diagnostic command-line interface. */
static void diagnostic_usage(FILE *f) {
    fputs("Usage: heat --diagnostic --rows R --cols C --version serial|data|sections|fused\n"
          "       [--threads N] [--repeat M] [--instrument]\n"
          "       [--profile --input FILE]\n"
          "       heat --diagnostic --rows R --cols C --prepare FILE\n", f);
}

static int diagnostic_main(int argc, char **argv) {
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

/* Shared solver interface and execution. */
static void usage(FILE *f) {
    fputs("Usage: heat --rows R --cols C [--steps K] [--version serial|row|column|tiled|persistent|persistent_explicit|critical|reduction|adaptive]\n"
          "       [--threads N] [--tile 16|32|64] [--repeat M] [--dump FILE] [--profile]\n"
          "       [--dump-previous FILE] (validation runs only)\n"
          "       [--schedule static|static,1|dynamic,1|dynamic,16|guided,1]\n"
          "       [--tol T --history FILE] (convergence; default step cap 2000)\n"
          "       heat --diagnostic --help (Task 6)\n", f);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--diagnostic")) return diagnostic_main(argc, argv);
    size_t R = 0, C = 0, K = 0, threads = 1, repeat = 1, tile = 0;
    const char *dump = NULL, *dump_previous = NULL, *version = "serial", *history_path = NULL;
    double tol = 0.0;
    int convergence = 0;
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
        else if (!strcmp(key, "--dump-previous")) dump_previous = val;
        else if (!strcmp(key, "--tol")) { if (!parse_tol(val, &tol)) goto invalid; convergence = 1; }
        else if (!strcmp(key, "--history")) history_path = val;
        else if (!strcmp(key, "--schedule")) schedule = val;
        else goto invalid;
    }
    int serial = !strcmp(version, "serial");
    int tiled = !strcmp(version, "tiled");
    int critical = !strcmp(version, "critical");
    int reduction = !strcmp(version, "reduction");
    int adaptive = !strcmp(version, "adaptive");
    if (convergence) {
        if (!have_k) { K = 2000; have_k = 1; }
        if ((!serial && !critical && !reduction) || K == 0 || K > 2000 || profile) goto invalid;
    } else if (critical || reduction || history_path) goto invalid;
    if (history_path && (repeat != 1 || (dump && !strcmp(dump, history_path)))) goto invalid;
    if (dump_previous && (profile || (dump && !strcmp(dump, dump_previous)) ||
                          (history_path && !strcmp(history_path, dump_previous)))) goto invalid;
    if ((tiled && tile != 16 && tile != 32 && tile != 64) || (!tiled && tile)) goto invalid;
    if ((!serial && !tiled && !critical && !reduction && !adaptive && strcmp(version, "row") && strcmp(version, "column") && strcmp(version, "persistent") && strcmp(version, "persistent_explicit")) || (serial && threads != 1) ||
        !threads || threads > INT_MAX || !repeat || repeat == SIZE_MAX ||
        R < 3 || C < 3 || !have_k || K == SIZE_MAX || R > SIZE_MAX/C ||
        R*C > SIZE_MAX/sizeof(double)) goto invalid;
    if (schedule && (strcmp(version, "row") ||
                     !parse_schedule(schedule, &schedule_kind, &chunk, &schedule_name)))
        goto invalid;
    size_t bytes = R*C*sizeof(double);
    double *a = malloc(bytes), *b = malloc(bytes);
    double *ra = NULL, *rb = NULL, *reference = NULL;
    double *history = history_path ? malloc(K*sizeof(*history)) : NULL;
    if (!profile) { ra = malloc(bytes); rb = malloc(bytes); }
    if (!a || !b || (!profile && (!ra || !rb)) || (history_path && !history)) {
        fputs("Allocation failed\n", stderr);
        free(a); free(b); free(ra); free(rb); free(history); return 1;
    }
    if (!serial) omp_set_dynamic(0);
    if (schedule) omp_set_schedule(schedule_kind, chunk);
    int ok = 1, actual = 1;
    double checksum = 0.0, max_error = 0.0, previous_max_error = 0.0, total = 0.0;
    const double *reference_previous = NULL;
    double *current = NULL;
    const char *selected = NULL;
    size_t steps = K, ref_steps = K;
    double residual = 0.0, ref_residual = 0.0;
    if (ra) {
        initialize(ra, R, C); initialize(rb, R, C);
        if (convergence)
            reference = solve_serial_convergence(ra, rb, R, C, K, tol, &ref_steps, &ref_residual, NULL);
        else reference = solve_serial(ra, rb, R, C, K);
        double ref_sum;
        reference_previous = reference == ra ? rb : ra;
        if (!check_grid(reference, R, C, &ref_sum) ||
            !check_grid(reference_previous, R, C, &ref_sum)) ok = 0;
    }
    for (size_t r = 0; r < repeat; ++r) {
        initialize(a, R, C); initialize(b, R, C);
        int team_ok = 1;
        double start = omp_get_wtime();
        if (convergence) {
            if (serial)
                current = solve_serial_convergence(a, b, R, C, K, tol, &steps, &residual, history);
            else if (critical)
                current = solve_critical(a, b, R, C, K, tol, (int)threads, &actual, &team_ok, &steps, &residual, history);
            else
                current = solve_reduction(a, b, R, C, K, tol, (int)threads, &actual, &team_ok, &steps, &residual, history);
        } else if (serial) current = solve_serial(a, b, R, C, K);
        else if (adaptive)
            current = solve_adaptive(a, b, R, C, K, (int)threads, &actual, &team_ok, &selected);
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
            /* The other allocation holds the previous timestep, or the initial grid for K=0. */
            const double *previous = current == a ? b : a;
            double previous_sum;
            if (!check_grid(previous, R, C, &previous_sum)) ok = 0;
            double previous_error = compare_grids(previous, reference_previous, R*C);
            if (previous_error > previous_max_error) previous_max_error = previous_error;
            if (previous_error > 1e-10) ok = 0;
            if (convergence && (steps != ref_steps || !isfinite(residual) ||
                fabs(residual-ref_residual) > 1e-10 ||
                (residual <= tol) != (ref_residual <= tol))) ok = 0;
        }
    }
    if (dump && !write_grid(dump, current, R, C)) ok = 0;
    if (dump_previous && !write_grid(dump_previous, current == a ? b : a, R, C)) ok = 0;
    if (history_path && !write_history(history_path, history, steps)) ok = 0;
    printf("version=%s rows=%zu cols=%zu K_actual=%zu N_requested=%zu N_actual=%d "
           "repeat=%zu time_s=%.9f checksum=%.17g max_error=",
           version, R, C, steps, threads, actual, repeat, total/repeat, checksum);
    if (reference) printf("%.17g", max_error);
    else printf("NA");
    printf(" ok=%d schedule=%s chunk=", ok, (serial || (adaptive && !strcmp(selected, "serial"))) ? "NA" : schedule_name);
    if (chunk) printf("%d", chunk);
    else printf("NA");
    if (tiled) printf(" tile=%zu", tile);
    if (adaptive) printf(" selected=%s threshold=%d", selected, ADAPTIVE_GRID);
    if (convergence) printf(" final_residual=%.17g converged=%d", residual, residual <= tol);
    if (reference) printf(" previous_max_error=%.17g", previous_max_error);
    putchar('\n');
    free(a); free(b); free(ra); free(rb); free(history);
    return ok ? 0 : 1;
invalid:
    usage(stderr);
    return 2;
}
