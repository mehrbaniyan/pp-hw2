#include "heat.h"
#include <omp.h>
#include <math.h>

double *solve_serial_convergence(double *old, double *next, size_t R,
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

double *solve_critical(double *old, double *next, size_t R, size_t C,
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

double *solve_reduction(double *old, double *next, size_t R, size_t C,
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
