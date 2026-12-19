#ifndef GRID_H
#define GRID_H

#include <stddef.h>
#include <stdio.h>

void initialize(double *a, size_t R, size_t C);
int write_grid(const char *path, const double *a, size_t R, size_t C);
int write_history(const char *path, const double *history, size_t steps);

#endif
