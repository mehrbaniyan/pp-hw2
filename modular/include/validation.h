#ifndef VALIDATION_H
#define VALIDATION_H

#include <stddef.h>

double compare_grids(const double *a, const double *b, size_t count);
int check_grid(const double *a, size_t R, size_t C, double *sum);

#endif
