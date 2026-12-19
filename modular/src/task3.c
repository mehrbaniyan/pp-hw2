#include "heat.h"
#include <omp.h>

double *solve_persistent(double *old, double *next, size_t R, size_t C,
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

double *solve_persistent_explicit(double *old, double *next, size_t R, size_t C,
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
