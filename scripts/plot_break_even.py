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
    ns = {int(r['N_actual']) for r in rows if r['version'] == 'persistent'}
    if len(ns) != 1:
        raise SystemExit('Expected one parallel thread count')
    h = ns.pop()
    result = []
    for g in grids:
        subset = [r for r in rows if int(r['rows']) == g]
        workload = {(r['cols'], r['repeat'], r['checksum']) for r in subset}
        if len(subset) != 6 or len(workload) != 1:
            raise SystemExit(f'Mixed or incomplete workload at G={g}')
        cols, repeat, checksum = workload.pop()
        if int(cols) != g or not math.isfinite(float(checksum)):
            raise SystemExit('Expected square grids and a finite checksum')
        found = {}
        for v, n in [('serial', 1), ('persistent', h)]:
            runs = [r for r in subset if r['version'] == v and int(r['N_actual']) == n]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three runs for G={g}, {v}, N={n}')
            times = [float(r['time_s']) for r in runs]
            if not all(math.isfinite(x) and x > 0 for x in times):
                raise SystemExit('Invalid timing')
            found[v] = statistics.median(times), min(times), max(times)
        sm, sl, sh = found['serial']
        pm, pl, ph = found['persistent']
        updates = (g-2)**2*100/1e6
        result.append(dict(G=g, K=100, N=h, repeat=int(repeat),
                           serial_median_s=sm, serial_min_s=sl, serial_max_s=sh,
                           persistent_median_s=pm, persistent_min_s=pl, persistent_max_s=ph,
                           speedup=sm/pm, speedup_min=sl/ph, speedup_max=sh/pl,
                           serial_MLUPS=updates/sm, persistent_MLUPS=updates/pm))
    return result


def plot(result, directory):
    x = [r['G'] for r in result]
    h = result[0]['N']
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for v, label, color, marker in [
        ('serial', 'Serial', '#777777', 'o'),
        ('persistent', f'Persistent (N={h})', '#9D4055', 's')
    ]:
        y = [1000*r[v+'_median_s'] for r in result]
        lo = [1000*r[v+'_min_s'] for r in result]
        hi = [1000*r[v+'_max_s'] for r in result]
        ax.errorbar(x, y, yerr=[[a-b for a,b in zip(y,lo)],
                               [b-a for a,b in zip(y,hi)]],
                    color=color, marker=marker, capsize=3, label=label)
    ax.set_yscale('log')
    ax.set_ylabel('Time (ms)')
    ax.legend(fontsize=9)

    ax = axes[1]
    y = [r['speedup'] for r in result]
    lo = [r['speedup_min'] for r in result]
    hi = [r['speedup_max'] for r in result]
    ax.errorbar(x, y, yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]],
                color='#237C80', marker='o', capsize=3, label='Serial / persistent')
    ax.axhline(1, linestyle='--', color='gray', linewidth=1, label='Break-even')
    ax.set(ylabel='Speedup', ylim=(0, 1.12*max(hi+[1])))
    ax.legend(fontsize=9)

    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xticks(x, labels=[str(g) for g in x])
        ax.set_xlabel('Grid size (G)')
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(directory/'break_even.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    result = summarize(rows)
    with (args.directory/'break_even.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plot(result, args.directory)
    for r in result:
        print(f"G={r['G']} N={r['N']} repeat={r['repeat']} "
              f"serial={r['serial_median_s']:.9f}s persistent={r['persistent_median_s']:.9f}s "
              f"S={r['speedup']:.3f} ({r['speedup_min']:.3f}–{r['speedup_max']:.3f})")


if __name__ == '__main__':
    main()
