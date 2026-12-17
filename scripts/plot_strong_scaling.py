import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(rows):
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' or
                       r['mode'] != 'fixed' or r['N_requested'] != r['N_actual'] or
                       r['K_requested'] != '100' or r['K_actual'] != '100' or
                       r['tile'] != 'NA' or r['chunk'] != 'NA' or
                       r['schedule'] != ('NA' if r['version'] == 'serial' else 'static')
                       for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    grids = sorted({int(r['rows']) for r in rows})
    ns = sorted({int(r['N_actual']) for r in rows if r['version'] != 'serial'})
    configs = [('serial', 1)] + [(v, n) for n in ns for v in ('row', 'persistent')]
    result = []
    for g in grids:
        subset = [r for r in rows if int(r['rows']) == g]
        workload = {(r['cols'], r['repeat'], r['checksum']) for r in subset}
        if len(workload) != 1 or len(subset) != 3*len(configs):
            raise SystemExit('Mixed or incomplete workload')
        cols, repeat, checksum = workload.pop()
        if int(cols) != g or not math.isfinite(float(checksum)):
            raise SystemExit('Expected square grids and a finite checksum')
        updates = (g-2)**2*100/1e6
        times = {}
        for v, n in configs:
            runs = [r for r in subset if r['version'] == v and int(r['N_actual']) == n]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three runs for G={g}, {v}, N={n}')
            values = [float(r['time_s']) for r in runs]
            if not all(math.isfinite(t) and t > 0 for t in values):
                raise SystemExit('Invalid timing')
            times[v, n] = statistics.median(values), min(values), max(values)

        baseline, base_min, base_max = times['serial', 1]
        for v, n in configs:
            med, lo, hi = times[v, n]
            speedup = baseline/med
            s_lo, s_hi = (1, 1) if v == 'serial' else (base_min/hi, base_max/lo)
            result.append(dict(G=g, K=100, version=v, N=n, repeat=int(repeat),
                               buffer_MiB=2*g*g*8/2**20,
                               median_s=med, min_s=lo, max_s=hi,
                               speedup=speedup, efficiency=speedup/n, MLUPS=updates/med,
                               speedup_min=s_lo, speedup_max=s_hi,
                               efficiency_min=s_lo/n, efficiency_max=s_hi/n,
                               MLUPS_min=updates/hi, MLUPS_max=updates/lo))
    return result, grids, ns


def plot(result, grids, ns, directory, metric, ylabel, filename):
    colors = {'row': '#237C80', 'persistent': '#9D4055'}
    labels = {'row': 'Basic row', 'persistent': 'Persistent row'}
    scale = 100 if metric == 'efficiency' else 1
    ncols = min(2, len(grids))
    fig, axes = plt.subplots(math.ceil(len(grids)/ncols), ncols,
                             figsize=(10, 3.6*math.ceil(len(grids)/ncols)), squeeze=False)
    for ax, g in zip(axes.flat, grids):
        subset = [r for r in result if r['G'] == g]
        serial = next(r for r in subset if r['version'] == 'serial')
        upper = []
        for v in ('row', 'persistent'):
            group = [r for r in subset if r['version'] == v]
            x = [r['N'] for r in group]
            y = [scale*r[metric] for r in group]
            lo = [scale*r[metric+'_min'] for r in group]
            hi = [scale*r[metric+'_max'] for r in group]
            upper.extend(hi)
            ax.errorbar(x, y, yerr=[[a-b for a, b in zip(y, lo)],
                                   [b-a for a, b in zip(y, hi)]],
                        color=colors[v], marker='o' if v == 'row' else 's',
                        capsize=3, label=labels[v])
        if metric == 'speedup':
            ax.plot(ns, ns, '--', color='gray', linewidth=1, label='Ideal')
            ax.axhline(1, color='black', linewidth=.8, linestyle=':')
            upper += ns
        elif metric == 'efficiency':
            ax.axhline(100, color='gray', linewidth=1, linestyle='--', label='Ideal')
            upper.append(100)
        else:
            ax.axhline(serial['MLUPS'], color='gray', linewidth=1,
                       linestyle='--', label='Serial median')
            ax.axhspan(serial['MLUPS_min'], serial['MLUPS_max'], color='gray', alpha=.12)
            upper.append(serial['MLUPS_max'])
        ax.set(title=f'G = {g}', xlabel='Threads', ylabel=ylabel,
               xticks=ns, ylim=(0, 1.12*max(upper)))
        if len(ns) == 1:
            ax.set_xlim(ns[0]-.5, ns[0]+.5)
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8, loc='best')
    for ax in list(axes.flat)[len(grids):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(directory/filename, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    result, grids, ns = summarize(rows)
    with (args.directory/'scaling.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    plot(result, grids, ns, args.directory, 'speedup', 'Speedup', 'speedup.png')
    plot(result, grids, ns, args.directory, 'efficiency', 'Efficiency (%)', 'efficiency.png')
    plot(result, grids, ns, args.directory, 'MLUPS', 'MLUPS', 'mlups.png')
    for r in result:
        print(f"G={r['G']} {r['version']:10s} N={r['N']} "
              f"median={r['median_s']:.9f}s min={r['min_s']:.9f} "
              f"max={r['max_s']:.9f} S={r['speedup']:.3f} "
              f"E={100*r['efficiency']:.2f}% MLUPS={r['MLUPS']:.2f}")


if __name__ == '__main__':
    main()
