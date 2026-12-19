#include "heat.h"
#include <omp.h>

double *solve_scheduled(double *old, double *next, size_t R, size_t C,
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

double *solve_column(double *old, double *next, size_t R, size_t C,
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

double *solve_tiled(double *old, double *next, size_t R, size_t C,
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
