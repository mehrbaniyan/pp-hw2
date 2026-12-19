#include "common.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int parse_tol(const char *s, double *out) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end || !isfinite(v) || v <= 0.0) return 0;
    *out = v;
    return 1;
}

int parse_size(const char *s, size_t *out) {
    if (!s || !*s) return 0;
    for (const char *p = s; *p; ++p) if (*p < '0' || *p > '9') return 0;
    char *end;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || *end || v > SIZE_MAX) return 0;
    *out = (size_t)v;
    return 1;
}

int parse_schedule(const char *s, omp_sched_t *kind, int *chunk,
                          const char **name) {
    if (!strcmp(s, "static")) { *kind = omp_sched_static; *chunk = 0; *name = "static"; }
    else if (!strcmp(s, "static,1")) { *kind = omp_sched_static; *chunk = 1; *name = "static"; }
    else if (!strcmp(s, "dynamic,1")) { *kind = omp_sched_dynamic; *chunk = 1; *name = "dynamic"; }
    else if (!strcmp(s, "dynamic,16")) { *kind = omp_sched_dynamic; *chunk = 16; *name = "dynamic"; }
    else if (!strcmp(s, "guided,1")) { *kind = omp_sched_guided; *chunk = 1; *name = "guided"; }
    else return 0;
    return 1;
}
