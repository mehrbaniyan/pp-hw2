#include "heat.h"
#include <omp.h>

/* Return the current grid after K swaps (also correct for odd K). */
double *solve_serial(double *old, double *next, size_t R,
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

double *solve_row(double *old, double *next, size_t R, size_t C,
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
