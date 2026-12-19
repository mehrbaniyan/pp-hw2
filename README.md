# Parallel Processing HW2: Parallel Heat Diffusion Simulator

**Student:** Abbas Mehrbaniyan (40433297)  
**Repository:** https://github.com/mehrbaniyan/pp-hw2  
**Deliverables:** `HW2_Report.pdf` (final report, included in the submission ZIP) and `predictions.md` (original predictions committed before the Task 2 sweep)

## Environment

All performance measurements ran on an Intel Core i7-4790 (4 physical cores / 8 SMT threads, `H = 8`, single socket, 8 MiB shared L3) under Ubuntu 24.04 on WSL2 (`6.18.58.1-microsoft-standard-WSL2`).

The bound experiments used `taskset -c 0-7`, `OMP_DYNAMIC=FALSE`, `OMP_PLACES=threads` and `OMP_PROC_BIND=spread`. The initial unbound run is retained separately for comparison. GCC 13.3.0 was used with `-std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra -lm`.

## Project Layout

- `heat.c` and `Makefile` — Serial Jacobi reference, OpenMP implementations, functional diagnostics, and targets for building, testing, benchmarking, profiling and plotting.
- `bandwidth.c` — Streaming triad for the supplemental cache and bandwidth experiment.
- `false_sharing.c` — Controlled column-block Jacobi experiment with aligned and split cache lines.
- `adaptive-rule.json`, `adaptive_rule.h` — Frozen adaptive rule, its training measurements and the compiled threshold.
- `scripts/` — Benchmark and profiling runners, residual history and section trace collection, and plotting scripts.
- `tests/` — Serial, parallel, convergence, adaptive, diagnostic, false-sharing, two-buffer and bandwidth correctness tests.
- `hardware/` — CPU topology, cache sizes, compiler, kernel, affinity and initial perf capability checks.
- `results/serial/`, `results/basic/` and `results/basic_bound/` — Serial correctness results and heatmaps for K = 1, 20 and 100; initial and bound OpenMP scaling.
- `results/loop/`, `results/schedule/` and `results/tile/` — Loop ordering, scheduling and spatial tiling comparisons (Task 2).
- `results/persistent/` and `results/barrier/` — Persistent regions and implicit/explicit barrier comparisons (Task 3).
- `results/convergence/` — Critical vs. reduction, convergence histories and matched fixed-step measurements (Task 4).
- `results/scaling/`, `results/break_even/` and `results/adaptive/` — Strong scaling, break-even point and adaptive execution with the frozen threshold of 256 (Task 5).
- `results/memory/` — Streaming bandwidth, finer Jacobi grid sweep, correctness tests and six sets of profiles.
- `results/buffers/` — Correctness test log for both Jacobi buffers.
- `results/fused/` — Separate optional one-pass diagnostics comparison, including G=2048 profiles.
- `results/false_sharing/` — Supplemental alignment comparison, with warm-ups, trials, correctness output and plot.
- `results/functional/` — Serial, data-parallel and sections diagnostics on identical grid snapshots (Task 6), including section traces and raw perf logs.
- `results/reproduction/` — Combined rerun of all eleven sweeps (158 warm-ups, 474 measured trials, 39 successful profiles), with the original results retained in their respective directories. Terminal logs are in `results/reproduction_{run,profile,tests}.txt`.

## Implementations

1. **Fixed-step solvers:** `serial`, `row`, `column`, `tiled`, `persistent`, `persistent_explicit` and `adaptive`. All use two row-major buffers and the same four-neighbor Jacobi update with fixed boundaries.
2. **Convergence:** `serial`, `critical` and `reduction` support a residual tolerance and a cap of 2000 steps. The actual iteration count and final residual are recorded.
3. **Functional parallelism:** `serial`, `data` and `sections` compute average temperature, maximum temperature and total change between two consecutive snapshots. The diagnostic timing excludes the heat solve.

## Two-Buffer Validation

Normal solver runs now compare both the current and previous buffers with their corresponding serial reference grids. The final-grid error is reported as `max_error` and the previous-grid error as `previous_max_error`. At K=0 both buffers represent the initial grid. Use `--dump-previous FILE` to export the previous grid; when using both dump options, specify different output files.

```bash
make test-buffers
./heat --version persistent --rows 35 --cols 37 --steps 7 --threads 4 \
    --dump /tmp/current.csv --dump-previous /tmp/previous.csv
```

All 168 two-buffer grid tests passed with zero error in both grids against the independent Python reference. The three invalid-input tests and the profiling-mode check also passed (see `results/buffers/tests.txt`). This validation was added after the performance experiments. The extra reference checks and dumps are outside the timed interval and are not performed in profiling mode; the timed solver implementations and archived timing results are unchanged.

## Useful Commands

```bash
sudo apt install build-essential python3 python3-numpy python3-matplotlib linux-tools-generic time

# Build and verify
make
make test
make test-buffers
./heat --help
./heat --diagnostic --help

# Small correctness examples
./heat --version serial --rows 35 --cols 37 --steps 7
./heat --version persistent --rows 35 --cols 37 --steps 7 --threads 4
./heat --version reduction --rows 64 --cols 64 --tol 0.1 --threads 8
./heat --diagnostic --version sections --rows 35 --cols 37 --threads 3

# Regenerate plots from recorded CSVs (no new measurements)
python3 scripts/plot_heatmaps.py results/serial
make plots EXPERIMENT=basic OUT=results/basic_bound
make plots EXPERIMENT=loop
make plots EXPERIMENT=all OUT=results/reproduction

# Run all experiments (default: results/all; use a fresh OUT for another run)
export OMP_DYNAMIC=FALSE
export OMP_PLACES=threads
export OMP_PROC_BIND=spread
taskset -c 0-7 make sweep OUT=results/reproduction_new

# Profile the new sweep (adjust PERF if the Linux tools package changes)
find /usr/lib/linux-tools* -name perf -type f
taskset -c 0-7 make profile OUT=results/reproduction_new \
    PERF=/usr/lib/linux-tools-6.8.0-155/perf
make plots OUT=results/reproduction_new
```

By default, `make sweep` runs all thirteen benchmark groups (including false sharing and the fused-diagnostics bonus), the serial grid examples, the convergence residual histories and the section traces under `results/all/`. `make profile` and `make plots` also default to the combined experiment. Use the same `OUT` path for all three targets. The combined plot target regenerates the heatmaps when the serial examples are present.

For individual experiments, use `EXPERIMENT=basic|loop|schedule|tile|persistent|barrier|convergence|scaling|break_even|adaptive|functional|false_sharing|fused` with the corresponding target. Specify a new `OUT` directory when measuring again; the benchmark scripts refuse to replace existing timing CSVs. The combined sweep also runs the residual history and section trace targets. Use `PERF_LOG=perf_switches` to reprofile an existing sweep without replacing the original perf logs. Set `GNU_TIME` to the path of GNU time if it differs from `/usr/bin/time`.

## Fused Diagnostics (Task 6 Bonus)

The optional `fused` version computes the three diagnostic statistics in one statically scheduled `parallel for`, using two sum reductions and a maximum reduction. It uses the same read-only grids after 99 and 100 timesteps and the same numerical tolerance as Task 6. The required serial, data and sections implementations and their original results remain unchanged.

```bash
make test-fused
OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread \
    taskset -c 0-7 make sweep EXPERIMENT=fused
OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread \
    taskset -c 0-7 make profile EXPERIMENT=fused PERF=/usr/lib/linux-tools-6.8.0-155/perf
make plots EXPERIMENT=fused
```

The separate sweep in `results/fused/` uses the original Task 6 grid sizes and thread counts, comparing serial, data and fused with a common repeat count at each size. The plots give execution time and direct speedup of fused over three-pass data at equal N; the CSV also retains speedup and efficiency relative to the fresh serial reference. Profiling compares data and fused at G=2048, N=3 and H with identical precomputed snapshots. No MLUPS are reported for diagnostics. Three logical passes read four doubles per interior cell (current three times and previous once); the fused pass needs two doubles. These are source-level reads, not measured DRAM bytes. Fewer parallel-region entry/exit events and reduced array traversal may improve performance; measured timings and counters determine whether they do.

## Controlled False-Sharing Experiment

In the supplemental Task 2 experiment I keep the grid, padded row pitch, column-block widths, update expression and persistent team identical. Buffer placement is the only intentional change: the first interior column starts at byte 0 (aligned) or byte 32 (split) of a 64-byte cache line in each row. Block widths are multiples of eight doubles, so aligned has no boundary line shared between writers, whereas split has N-1 such lines per interior row. I compare 514×66 and 514×514 at K=200 and N=1,4,8 (where available), with one warm-up and three trials per configuration. The single-thread runs control for alignment effects without inter-thread sharing. All outputs are checked against the serial Jacobi reference.

```bash
getconf LEVEL1_DCACHE_LINESIZE
make test-false-sharing
OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread \
    taskset -c 0-7 make sweep EXPERIMENT=false_sharing
make plots EXPERIMENT=false_sharing
```

The timing excludes initialization and comparison, includes the persistent region and pointer swaps, and uses the same repeat count within each grid. The split/aligned timing ratio is the main comparison. Ordinary alignment/vectorization effects can also matter; the comparison does not count coherence transfers directly or quantify the portion of the slowdown of the original column-major traversal. The experiment requires 64-byte cache lines.

## Adaptive Rule

Task 5b uses the seven training sizes 16, 32, 64, 128, 256, 512 and 1024. The rule takes the first size for which the lower speedup bound (minimum serial time / maximum persistent time) is above 1 at that size and every larger training size. If there is no such size, it chooses serial only (threshold 0). The script reproduces the original threshold of 256 from the original break-even trials, not from Task 5c.

```bash
# Recreate or check the original frozen rule without measuring anything
make adaptive-rule
python3 scripts/adaptive_rule.py results/break_even/timings.csv --check
make
```

The generated JSON records the training CSV, its LF-normalized SHA-256, K, H, the speedup ranges and threshold. The header supplies the same threshold to the solver. Normal builds and sweeps reuse the frozen rule; new adaptive sweeps copy the JSON into their output directory. Historical plots use the threshold recorded in their own timing CSV.

To recalibrate for a different machine, run Task 5b in a fresh directory, then run `make adaptive-rule TRAINING=results/new_break_even/timings.csv` and rebuild **before** running Task 5c in a new directory. This is a new training experiment, not a revision of the original results. The rule was automated after the original experiments; the original threshold and archived results remain unchanged.

## Memory Bandwidth and Cache-Size Crossover

This supplemental Task 5 experiment compares a streaming triad with the finer Jacobi sweep around the reported 8 MiB L3. The triad uses three arrays of 8,388,608 doubles (192 MiB total), static worksharing inside one parallel region, and N = 1, 2, 4, 8. I count two double reads and one double write per element. The reported logical GB/s is not a direct measurement of DRAM traffic from the triad or Jacobi.

The Jacobi sweep uses the unchanged serial and persistent solvers at G = 512, 640, 704, 768, 896 and 1024, K = 100, and persistent N = 1, 2, 4 and 8. Both buffers are checked against the reference. Each configuration has one warm-up and three measured trials; the second trial reverses the order. The 27 bandwidth tests, four invalid-input tests, 12 measured bandwidth trials, 90 Jacobi trials and 18 profiles all passed. Original Task 5 measurements and the adaptive rule remain unchanged.

To reproduce in a fresh directory:

```bash
make
gcc -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra bandwidth.c -o /tmp/hw2_bandwidth -lm
export OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread
taskset -c 0-7 python3 tests/test_bandwidth.py /tmp/hw2_bandwidth
taskset -c 0-7 python3 scripts/benchmark_memory.py --bandwidth /tmp/hw2_bandwidth --out results/memory_new
PERF=$(find /usr/lib/linux-tools* -name perf -type f | sort -V | tail -n 1)
for G in 512 640 704 768 896 1024; do
    taskset -c 0-7 python3 scripts/profile_heat.py --out results/memory_new \
        --experiment scaling --grid "$G" --perf "$PERF" --log-dir "perf/$G" || break
done
python3 scripts/plot_memory.py results/memory_new

# Regenerate plots using stored measurements
python3 scripts/plot_memory.py results/memory
```

The supplemental experiment runs separately from the default Makefile sweep. Raw files in `results/memory/` include `bandwidth_warmup.csv`, `bandwidth_timings.csv`, `warmup.csv`, `timings.csv` and the six `perf/<G>/` directories. The plot script produces `bandwidth.csv`, `memory.csv`, `memory_counters.csv` and their plots.

The streaming median peaks at 15.514 GB/s at N = 4 and is 15.105 GB/s at N = 8. Persistent H throughput falls from 3318.89 to 1830.66 MLUPS between G = 640 and 704; the generic misses per update increase and IPC decreases sharply between 704 and 768. These results support the cache-pressure and shared-throughput explanations. They do not establish an exact L3 threshold or directly prove that Jacobi saturates memory bandwidth.

## Controlled SMT Placement

I compare the unchanged persistent solver at G = 256, 512 and 1024, K = 100, with static scheduling. The five masks are 0,2 (two separate reported cores), 0,1 (two sibling CPUs), 0,2,4,6 (four separate cores), 0,1,2,3 (four threads on two reported cores) and 0-7 (all eight). The script checks the guest topology, restricts process affinity and sets explicit OpenMP places. It probes each thread's affinity and checks both Jacobi buffers before the sweep.

```bash
make
taskset -c 0-7 python3 scripts/benchmark_smt.py --check-only
taskset -c 0-7 python3 scripts/benchmark_smt.py --out results/smt_new
python3 scripts/plot_smt.py results/smt_new

# Regenerate plots from the original measurements
python3 scripts/plot_smt.py results/smt
```

All 15 warm-ups and 45 measured trials passed. Each grid uses a common repeat count and three trials, reversing the order on the second trial. The eight-thread median throughput is 1.373x and 1.131x that of four separate threads at G = 256 and 512, respectively; at G = 1024 the ratio is 0.977 and its min–max bounds cross 1. At equal thread counts the separate/sibling ranges also cross 1. These guest-affinity measurements do not establish physical host placement under WSL2. The experiment runs separately from the default sweep and does not change the solver or adaptive rule. Raw data, affinity and topology logs, plots and comparison CSVs are in `results/smt/`.

## Modular Implementation

The original `heat.c` remains the benchmarked reference and the default Makefile is unchanged. The alternative in `modular/` has a separate translation unit for each task (`task1.c` through `task6.c`, plus `task6_bonus.c`), with shared stencil, grid, validation and parsing functions. It uses the root adaptive rule rather than a separate threshold.

```bash
make heat
make -C modular
make -C modular lto
OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread \
    taskset -c 0-7 make -C modular test

# Compare the three builds in a fresh directory
OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread \
    taskset -c 0-7 python3 scripts/benchmark_modular.py --out results/modular_new
python3 scripts/plot_modular.py results/modular_new

# Regenerate the original comparison plots
python3 scripts/plot_modular.py results/modular
```

The modular executables are `modular/build/heat` and `modular/build/heat_lto`; the latter enables `-flto`. Both builds pass the existing solver and diagnostics tests and all 27 direct grid/residual-history and four direct diagnostic comparisons. The benchmark compares eight solver workloads (G=256 and 1024, K=100) and four diagnostic workloads (G=2048), with a common repeat count and three rotated trials per workload. All 36 warm-ups and 108 timings passed. All 24 min–max speedup bounds relative to the original include 1. The equally weighted geometric mean speedups across this workload set are 0.981x and 0.972x for modular and LTO. Fused remains the fastest tested diagnostic configuration for all builds. LTO is optional rather than a guaranteed improvement. Logs, binary hashes, raw timing CSVs, tables and plots are preserved in `results/modular/`. This comparison is separate from the default sweep.

## Notes & Platform Limitations

- Each configuration has one warm-up and three measured trials. Reports use the median and min/max; the time in the CSV is per simulation or diagnostic operation, normalized by the repeat count.
- The timed intervals exclude initialization and reference correctness checks. Hardware profiles measure whole-process user-mode events; diagnostic profiling uses precomputed snapshots. Cache misses are not a direct measurement of memory bandwidth.
- The WSL2 guest does not expose the CPU frequency governor. The default `perf` wrapper could not find a matching kernel binary, so I used the working binaries from the Ubuntu Linux tools packages (`6.8.0-151` initially and `6.8.0-155` for the final profiling). The unrestricted context-switch probe was also reported as `context-switches:u` and returned zero. To measure process-wide switches, the updated profiler runs GNU `time -v` inside `perf stat` and saves a separate `.time.txt` log for each process. The CSV includes voluntary, involuntary, total and per-repeat context switches. The original user-mode perf field is retained for comparison, not interpreted as the total. Perf counts include the small time-wrapper overhead, and GNU time includes setup and teardown; neither measures host-level Windows scheduling.
- All correctness tests passed in the final run. The separate original loop profile parser limitation and failed functional profiling attempt are retained, together with the recovered counters and successful rerun.
- Some short workloads accumulated less than 100 ms of measured work per trial. All measured trials are retained, including slow trials; the final report discusses the timing variation and differences between the two sweeps.
