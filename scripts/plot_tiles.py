import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark import TILES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' or
                       r['N_requested'] != r['N_actual'] or r['schedule'] != 'static' or
                       r['chunk'] != 'NA' for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    configs = [('row', 'NA')] + [('tiled', str(b)) for b in TILES]
    grids = sorted({int(r['rows']) for r in rows})
    ns = sorted({int(r['N_actual']) for r in rows})
    result = []
    for g in grids:
        grid_rows = [r for r in rows if int(r['rows']) == g]
        work = {(r['cols'], r['K_actual'], r['repeat'], r['checksum']) for r in grid_rows}
        if len(work) != 1 or len(grid_rows) != len(ns)*len(configs)*3:
            raise SystemExit('Mixed or incomplete workload')
        C, K, repeat, checksum = work.pop()
        C, K, repeat = map(int, (C, K, repeat))
        if C != g:
            raise SystemExit('Expected square benchmark grids')
        updates = (g-2)*(C-2)*K/1e6
        for n in ns:
            group = []
            for version, tile in configs:
                runs = [r for r in grid_rows if int(r['N_actual']) == n and
                        r['version'] == version and r['tile'] == tile]
                if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                    raise SystemExit('Expected three runs for each tile and untiled row')
                times = [float(r['time_s']) for r in runs]
                if not all(math.isfinite(t) and t > 0 for t in times):
                    raise SystemExit('Invalid timing')
                med = statistics.median(times)
                group.append(dict(G=g, K=K, N=n, version=version, tile=tile, repeat=repeat,
                                  median_s=med, min_s=min(times), max_s=max(times), MLUPS=updates/med))
            for r in group:
                r['time_over_row'] = r['median_s']/group[0]['median_s']
                r['speedup_over_row'] = group[0]['median_s']/r['median_s']
            result.extend(group)
    with (args.directory/'tiles.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    labels = ['Untiled', '16 x 16', '32 x 32', '64 x 64']
    colors = ['#237C80', '#9D4055', '#AD853B', '#62577F']
    fig, axes = plt.subplots(len(grids)*len(ns), 2, figsize=(10, 3.5*len(grids)*len(ns)), squeeze=False)
    for i, (g,n) in enumerate((g,n) for g in grids for n in ns):
        group = [r for r in result if r['G'] == g and r['N'] == n]
        updates = (g-2)**2*group[0]['K']/1e6
        for ax, metric in zip(axes[i], ('Time (s)', 'MLUPS')):
            if metric == 'Time (s)':
                y = [r['median_s'] for r in group]
                lo = [r['min_s'] for r in group]
                hi = [r['max_s'] for r in group]
            else:
                y = [r['MLUPS'] for r in group]
                lo = [updates/r['max_s'] for r in group]
                hi = [updates/r['min_s'] for r in group]
            ax.bar(range(4), y, color=colors, yerr=[[a-b for a,b in zip(y,lo)],
                                                   [b-a for a,b in zip(y,hi)]], capsize=3)
            ax.set(xticks=range(4), xticklabels=labels, ylabel=metric,
                   ylim=(0, 1.12*max(hi)), title=f'G = {g}, N = {n}')
            ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(args.directory/'tiles.png', dpi=220)
    plt.close(fig)
    for r in result:
        print(f"G={r['G']} N={r['N']} {r['version']} tile={r['tile']} "
              f"median={r['median_s']:.6f}s min={r['min_s']:.6f} max={r['max_s']:.6f} "
              f"MLUPS={r['MLUPS']:.2f} time/row={r['time_over_row']:.3f}")


if __name__ == '__main__':
    main()
