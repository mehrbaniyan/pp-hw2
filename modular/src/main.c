#include "heat.h"
#include "grid.h"
#include "common.h"
#include "validation.h"
#include "diagnostics.h"
#include "adaptive_rule.h"
#include <math.h>
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
