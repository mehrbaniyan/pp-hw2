import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_functional import GRIDS, configurations, close_stats, STATS


def summarize(rows, fused=False):
    if not rows or any(r['status'] != 'ok' or r['ok'] != '1' or
                       r['N_requested'] != r['N_actual'] for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    if {int(r['G']) for r in rows} != set(GRIDS):
        raise SystemExit('Incorrect diagnostic sizes')
    h = max(int(r['N_requested']) for r in rows)
    configs = configurations(h, fused)
    result = []
    for g in GRIDS:
        subset = [r for r in rows if int(r['G']) == g]
        if len(subset) != 3*len(configs) or len({r['repeat'] for r in subset}) != 1:
            raise SystemExit(f'Mixed or incomplete workload at G={g}')
        ref = next(r for r in subset if r['version'] == 'serial')
        if not all(close_stats(r, ref) for r in subset):
            raise SystemExit(f'Statistic check failed at G={g}')
        found = {}
        for v, n in configs:
            runs = [r for r in subset if r['version'] == v and int(r['N_requested']) == n]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three {v} runs at G={g}, N={n}')
            times = [float(r['time_s']) for r in runs]
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise SystemExit('Invalid timing')
            found[v, n] = statistics.median(times), min(times), max(times)
        sm, sl, sh = found['serial', 1]
        for (v, n), (med, lo, hi) in found.items():
            speedup = sm/med
            s_lo, s_hi = (1, 1) if v == 'serial' else (sl/hi, sh/lo)
            result.append(dict(G=g, version=v, N=n, repeat=int(ref['repeat']),
                               median_s=med, min_s=lo, max_s=hi, speedup=speedup,
                               speedup_min=s_lo, speedup_max=s_hi, efficiency=speedup/n,
                               efficiency_min=s_lo/n, efficiency_max=s_hi/n,
                               **{k: float(ref[k]) for k in STATS}))
    return result


def plot(result, directory):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    styles = [('data', 'Data parallel', '#237C80', 'o'),
              ('sections', 'Sections', '#9D4055', 's')]
    for kind, filename, ylabel in [
        ('time', 'functional_time.png', 'Time (ms)'),
        ('speedup', 'functional_speedup.png', 'Speedup'),
        ('efficiency', 'functional_efficiency.png', 'Efficiency (%)')
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, g in zip(axes, GRIDS):
            subset = [r for r in result if r['G'] == g]
            serial = next(r for r in subset if r['version'] == 'serial')
            ns = sorted({r['N'] for r in subset})
            if kind == 'time':
                ax.axhline(serial['median_s']*1000, color='gray', ls='--', label='Serial median')
                ax.axhspan(serial['min_s']*1000, serial['max_s']*1000, color='gray', alpha=.15)
                keys = ('median_s','min_s','max_s')
                factor = 1000
                ax.set_yscale('log')
            else:
                factor = 100 if kind == 'efficiency' else 1
                keys = (kind, kind+'_min', kind+'_max')
                ax.axhline(factor, color='gray', ls='--', lw=1, label='Serial reference')
                if kind == 'speedup':
                    ax.plot(ns, ns, color='gray', ls=':', lw=1, label='Ideal')
            for v, label, color, marker in styles:
                data = [r for r in subset if r['version'] == v]
                x = [r['N'] for r in data]
                y, lo, hi = [[factor*r[k] for r in data] for k in keys]
                ax.errorbar(x, y, yerr=[[a-b for a,b in zip(y,lo)],
                                       [b-a for a,b in zip(y,hi)]],
                            color=color, marker=marker, capsize=3, label=label)
            ax.set(title=f'G = {g}', xlabel='Threads (N)', xticks=ns)
            if kind != 'time':
                ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=.2)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(directory/filename, dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'functional.csv').open() as f:
        result = summarize(list(csv.DictReader(f)))
    with (args.directory/'functional_scaling.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plot(result, args.directory)
    for r in result:
        print(f"G={r['G']} {r['version']:8s} N={r['N']} "
              f"median={r['median_s']:.9f}s min={r['min_s']:.9f} max={r['max_s']:.9f} "
              f"S={r['speedup']:.3f} E={100*r['efficiency']:.2f}%")


if __name__ == '__main__':
    main()
