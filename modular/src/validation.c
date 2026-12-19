#include "validation.h"
#include <math.h>

double compare_grids(const double *a, const double *b, size_t count) {
    double error = 0.0;
    for (size_t p = 0; p < count; ++p) {
        if (!isfinite(a[p]) || !isfinite(b[p])) return INFINITY;
        double d = fabs(a[p] - b[p]);
        if (d > error) error = d;
    }
    return error;
}

int check_grid(const double *a, size_t R, size_t C, double *sum) {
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
