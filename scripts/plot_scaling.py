import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    if not rows or any(r['status'] != 'ok' or r['ok'] != '1' for r in rows):
        raise SystemExit('Incomplete or failed measurements; inspect timings.csv')
    workload = {(r['rows'], r['cols'], r['K_actual'], r['repeat']) for r in rows}
    if len(workload) != 1:
        raise SystemExit('Mixed workloads or repeat counts')
    R, C, K, repeat = map(int, workload.pop())
    for r in rows:
        groups[r['version'], int(r['N_actual'])].append(r)
    if ('serial', 1) not in groups:
        raise SystemExit('Serial reference missing')
    for key, runs in groups.items():
        if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
            raise SystemExit(f'Expected three distinct measured runs for {key}')
    def stats(runs):
        t = [float(r['time_s']) for r in runs]
        return statistics.median(t), min(t), max(t)
    base, base_min, base_max = stats(groups['serial', 1])
    result = []
    for (version, n), runs in sorted(groups.items(), key=lambda x: (x[0][0] != 'serial', x[0][1])):
        med, lo, hi = stats(runs)
        speedup = base/med
        result.append(dict(version=version, N=n, repeat=repeat, median_s=med, min_s=lo,
                           max_s=hi, speedup=speedup, efficiency=speedup/n,
                           MLUPS=(R-2)*(C-2)*K/1e6/med,
                           speedup_min=base_min/hi if version != 'serial' else 1,
                           speedup_max=base_max/lo if version != 'serial' else 1))
    with (args.directory/'scaling.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    par = [r for r in result if r['version'] == 'row']
    n = [r['N'] for r in par]
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric, label in zip(axes, ('speedup', 'efficiency'), ('Speedup (serial / parallel)', 'Efficiency (%)')):
        y = [r[metric]*(100 if metric == 'efficiency' else 1) for r in par]
        lo = [r['speedup_min']/(r['N'] if metric == 'efficiency' else 1)*(100 if metric == 'efficiency' else 1) for r in par]
        hi = [r['speedup_max']/(r['N'] if metric == 'efficiency' else 1)*(100 if metric == 'efficiency' else 1) for r in par]
        ax.errorbar(n, y, yerr=[[max(0, a-b) for a,b in zip(y,lo)], [max(0,b-a) for a,b in zip(y,hi)]],
                    fmt='o-', color='#237C80', capsize=4, label='Basic row OpenMP')
        ax.plot(n, n if metric == 'speedup' else [100]*len(n), '--', color='#9D4055', label='Ideal')
        ax.set(xlabel='Threads (N)', ylabel=label, xticks=n, ylim=(0,None))
        ax.grid(axis='y', alpha=.25)
        ax.legend(fontsize=9)
    fig.suptitle(f'Basic OpenMP scaling ({R} × {C}, K = {K})')
    fig.tight_layout()
    fig.savefig(args.directory/'scaling.png', dpi=220)
    plt.close(fig)
    for r in result:
        print(f"{r['version']:6s} N={r['N']:2d} median={r['median_s']:.6f}s "
              f"min={r['min_s']:.6f} max={r['max_s']:.6f} "
              f"S={r['speedup']:.3f} E={100*r['efficiency']:.2f}% MLUPS={r['MLUPS']:.2f}")


if __name__ == '__main__':
    main()
