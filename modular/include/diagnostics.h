#ifndef DIAGNOSTICS_H
#define DIAGNOSTICS_H

#include <stddef.h>

typedef struct {
    double avg, max_temp, total_change;
} Statistics;

Statistics stats_fused(const double *previous, const double *current,
                              size_t R, size_t C, int threads, int *actual, int *team_ok);
int diagnostic_main(int argc, char **argv);

#endif
