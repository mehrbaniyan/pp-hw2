#include "heat.h"
#include <omp.h>

/* Rule fixed using the break-even measurements, before the held-out sweep. */
#include "adaptive_rule.h"

double *solve_adaptive(double *old, double *next, size_t R, size_t C,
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
