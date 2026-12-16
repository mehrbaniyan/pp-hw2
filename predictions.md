# Predictions before Task 2 — Parallel Processing HW2

Name: Abbas Mehrbaniyan  
Student ID: 40433297  
Instructor: Dr. Farshad Khunjush

I expect to use the same Intel Core i7-4790 machine as in HW1 (4 physical cores and 8 logical CPUs under WSL2, 64-byte cache lines, 32 KiB L1d and 256 KiB L2 per reported core, and 8 MiB shared L3). I will verify the current environment before measuring. These are hypotheses, not measured results. I will retain the committed predictions and compare them with the results in the report.

## 1. Loop order (Task 2a)

I predict the row-based version will be faster than the column-based version at G = 1024 and N = 2 and H. The row-major arrays store eight double values in a 64-byte cache line. The inner row-based loop accesses consecutive values, which should help spatial locality, prefetching and vectorization. In the column-based version the inner-loop stride is 8192 bytes. I expect lower MLUPS and more cache misses per update for the column-based version, if the counters are available.

Column decomposition may also cause false sharing when adjacent thread-owned columns occupy the same cache line. I will not attribute the entire difference to false sharing because loop order changes the access pattern too. I would check this using cache counters and, if needed, a separate controlled column-boundary experiment.

## 2. Scheduling (Task 2b)

I predict static block scheduling without a chunk will have the lowest median time at N = H. Each interior row contains the same number of cells and uses the same stencil, so there is little expected computational load imbalance. I expect static,1 to have low dispatch overhead but possibly worse locality because consecutive rows are assigned to different threads. I expect dynamic,1 to be the slowest because of repeated work requests; dynamic,16 and guided,1 should reduce that overhead. My expected order is static block, static,1, guided,1 or dynamic,16, then dynamic,1. I am less certain about the order of the two middle dynamic policies.

## 3. Spatial tiling (Task 2c)

Two double buffers occupy 16 MiB at G = 1024 and 64 MiB at G = 2048, both above the expected 8 MiB L3. I predict tiling has a greater chance of improving performance at G = 2048. I expect 32 x 32 to be a reasonable compromise between locality and tile-loop overhead; 16 x 16 may add more overhead, while 64 x 64 may benefit from longer contiguous inner loops. My tentative prediction is that 32 x 32 will be the best tile at G = 1024 and 64 x 64 at G = 2048, but I am not confident in this ranking.

The untiled row version already reuses neighboring rows. Spatial tiling does not eliminate the timestep barrier or necessarily reduce memory traffic substantially. I expect the gain, if any, over untiled rows to be modest. I will compare all three tile sizes and the untiled solver, and profile the best tile and untiled solver at G = 2048. Cache misses alone will not establish bandwidth saturation.

## 4. Persistent regions (Task 3)

I predict one persistent parallel region will be faster than repeated parallel regions, with the largest repeated/persistent time ratio at G = 32 and a smaller ratio at G = 1024. The repeated version enters and leaves a region K times; the persistent version enters once but still needs synchronization after updating the grid and after swapping the pointers. OpenMP may reuse its OS worker threads, so repeated region entry does not necessarily create new OS threads. I expect nowait followed immediately by an explicit barrier to give little or no speedup compared with the implicit loop-end barrier, since both enforce the same dependency.

## 5. Reduction and convergence (Task 4)

I predict the max reduction version will be faster than merging one local maximum per thread using critical, especially at higher N. The critical merges are serialized while the reduction lets OpenMP combine private maxima. I expect the relative difference to be more noticeable at G = 64 than G = 256. Calculating the residual adds an absolute difference and maximum operation per cell, so I expect a convergence-enabled timestep to cost more than a fixed-work timestep under comparable conditions. All three versions should agree on the stopping timestep and the final grid within the required tolerance. I will not calculate convergence speedup for unequal work.

## 6. Scaling and conditional execution (Task 5)

I predict serial execution will be faster at G = 16 and 32. I expect a crossover between serial and persistent parallel execution at H somewhere between G = 128 and G = 512. I will select the actual rule from Task 5b measurements and commit it before evaluating G = 48, 192 and 768. This prediction is not the frozen adaptive rule.

For larger grids I expect speedup to improve from N = 1 to 4, but the extra improvement from 4 to H may be smaller because of shared execution resources, cache pressure or memory traffic. I will check scaling and the available counters rather than assume that SMT or bandwidth is the cause. WSL2 guest topology does not establish physical host placement.

## 7. Functional parallelism (Task 6)

### Sequential

I expect the sequential three-pass version to be competitive at G = 256 because it avoids parallel-region and reduction overhead. Small input grids may remain in cache between passes.

### Data parallel

I predict the three-pass data-parallel version will give the best scaling at G = 1024 and 2048 and will be faster than the sections version at H. All N threads can contribute to each function, but the required version enters three parallel regions per diagnostic operation. I expect that overhead to reduce the benefit at G = 256 and small N.

### Functional parallel (sections)

I predict sections will improve up to about N = 3, with little further improvement at N = 4 and H. There are only three independent functions, and the operation cannot finish before the slowest section finishes. I expect compute_total_change to be relatively expensive because it reads both grids and sums absolute differences. I am less certain whether it will be slower than compute_max, since arithmetic and vectorization may differ. I expect sections to be competitive with data parallel at G = 256 and N = 2 or 3 because it uses one region instead of three. I will check section durations and thread IDs in a separate instrumented run, not in the main timing.

## Summary

I expect row-based static block scheduling and persistent regions to give the most consistent improvements for the solver. I expect tiling to depend on size and reduction to reduce synchronization costs relative to critical merging. For diagnostics I expect sequential execution to remain competitive for small grids, functional parallelism to scale only to about three useful workers, and data parallelism to scale better for large grids. I will explain where these predictions were wrong without modifying this file after committing it.
