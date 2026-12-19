#ifndef HEAT_H
#define HEAT_H

#include <stddef.h>

/* Same arithmetic as Part B. Both buffers have fixed boundaries. */
static inline double update_cell(const double *old, size_t p, size_t C) {
    return 0.25 * (old[p-C] + old[p+C] + old[p-1] + old[p+1]);
}

double *solve_serial(double *old, double *next, size_t R,
                            size_t C, size_t K);
double *solve_row(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok);

double *solve_scheduled(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok);
double *solve_column(double *old, double *next, size_t R, size_t C,
                         size_t K, int threads, int *actual, int *team_ok);
double *solve_tiled(double *old, double *next, size_t R, size_t C,
                           size_t K, int threads, size_t B, int *actual, int *team_ok);

double *solve_persistent(double *old, double *next, size_t R, size_t C,
                                size_t K, int threads, int *actual, int *team_ok);
double *solve_persistent_explicit(double *old, double *next, size_t R, size_t C,
                                size_t K, int threads, int *actual, int *team_ok);

double *solve_serial_convergence(double *old, double *next, size_t R,
                                        size_t C, size_t K, double tol,
                                        size_t *steps, double *final_residual,
                                        double *history);
double *solve_critical(double *old, double *next, size_t R, size_t C,
                              size_t K, double tol, int threads, int *actual,
                              int *team_ok, size_t *steps, double *final_residual,
                              double *history);
double *solve_reduction(double *old, double *next, size_t R, size_t C,
                               size_t K, double tol, int threads, int *actual,
                               int *team_ok, size_t *steps, double *final_residual,
                               double *history);

double *solve_adaptive(double *old, double *next, size_t R, size_t C,
                              size_t K, int threads, int *actual, int *team_ok,
                              const char **selected);

#endif
