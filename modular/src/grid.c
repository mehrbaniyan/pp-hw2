#include "grid.h"
#include <string.h>

void initialize(double *a, size_t R, size_t C) {
    memset(a, 0, R*C*sizeof(*a));
    for (size_t j = 1; j < C-1; ++j) a[j] = 100.0;
}

int write_grid(const char *path, const double *a, size_t R, size_t C) {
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

int write_history(const char *path, const double *history, size_t steps) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 0; }
    int ok = (fprintf(f, "step,residual\n") >= 0);
    for (size_t t = 0; t < steps && ok; ++t)
        if (fprintf(f, "%zu,%.17g\n", t+1, history[t]) < 0) ok = 0;
    if (fclose(f) != 0) ok = 0;
    return ok;
}
