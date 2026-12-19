#include "diagnostics.h"
#include <omp.h>
#include <math.h>

/* Bonus: compute all three diagnostics in one read-only pass. */
Statistics stats_fused(const double *previous, const double *current,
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
