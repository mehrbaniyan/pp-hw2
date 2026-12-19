#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static size_t positive(const char *s)
{
    char *end;
    if (!s[0] || s[0] < '0' || s[0] > '9') return 0;
    errno = 0;
    unsigned long long n = strtoull(s, &end, 10);
    return errno || *end || n > SIZE_MAX ? 0 : (size_t)n;
}

int main(int argc, char **argv)
{
    size_t n, threads, repeat;
    if (argc != 4 || !(n = positive(argv[1])) ||
        !(threads = positive(argv[2])) || !(repeat = positive(argv[3])) ||
        threads > INT_MAX || n > SIZE_MAX / sizeof(double)) {
        fprintf(stderr, "Usage: %s elements threads repeat\n", argv[0]);
        return 2;
    }
    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    double *c = malloc(n * sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "Allocation failed\n");
        free(a); free(b); free(c);
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        a[i] = 0.0;
        b[i] = (i % 97) * 0.25;
        c[i] = (i % 89) * 0.5;
    }

    int actual = 0;
    double start = omp_get_wtime();
    #pragma omp parallel num_threads((int)threads) default(none) shared(a,b,c,n,repeat,actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();
        for (size_t r = 0; r < repeat; ++r) {
            double scalar = 2.0 + (r % 2);
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i)
                a[i] = b[i] + scalar * c[i];
        }
    }
    double elapsed = omp_get_wtime() - start;

    double max_error = 0.0, checksum = 0.0;
    double scalar = 2.0 + ((repeat - 1) % 2);
    int ok = actual == (int)threads && isfinite(elapsed) && elapsed > 0.0;
    for (size_t i = 0; i < n; ++i) {
        double expected = (i % 97) * 0.25 + scalar * ((i % 89) * 0.5);
        double error = fabs(a[i] - expected);
        if (!isfinite(a[i]) || error > 1e-12) ok = 0;
        if (error > max_error) max_error = error;
        checksum += a[i];
    }
    double seconds = elapsed / repeat;
    // Logical bytes: two double reads and one double write per element.
    double gbps = 24.0 * n / seconds / 1e9;
    printf("elements=%zu N_requested=%zu N_actual=%d repeat=%zu "
           "time_s=%.12f GBps=%.9f checksum=%.17g max_error=%.17g ok=%d\n",
           n, threads, actual, repeat, seconds, gbps, checksum, max_error, ok);
    free(a); free(b); free(c);
    return ok ? 0 : 1;
}
