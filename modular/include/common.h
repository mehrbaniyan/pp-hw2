#ifndef COMMON_H
#define COMMON_H

#include <stddef.h>
#include <omp.h>

int parse_tol(const char *s, double *out);
int parse_size(const char *s, size_t *out);
int parse_schedule(const char *s, omp_sched_t *kind, int *chunk,
                          const char **name);

#endif
