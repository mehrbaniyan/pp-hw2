import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark import SCHEDULES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory / 'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['version'] != 'row' or r['ok'] != '1' or r['status'] != 'ok'
                       or r['N_requested'] != r['N_actual'] for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    work = {(r['rows'], r['cols'], r['K_actual'], r['repeat'], r['checksum']) for r in rows}
    if len(work) != 1:
        raise SystemExit('Mixed workloads')
    R, C, K, repeat, checksum = work.pop()
    R, C, K, repeat = map(int, (R, C, K, repeat))
    ns = sorted({int(r['N_actual']) for r in rows})
    if len(rows) != len(ns)*len(SCHEDULES)*3:
        raise SystemExit('Unexpected number of measurements')
    updates = (R-2)*(C-2)*K/1e6
    result = []
    for n in ns:
        for spec in SCHEDULES:
            name, _, chunk = spec.partition(',')
            runs = [r for r in rows if int(r['N_actual']) == n and
                    r['schedule'] == name and r['chunk'] == (chunk or 'NA')]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three runs for {spec}, N={n}')
            times = [float(r['time_s']) for r in runs]
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise SystemExit('Invalid timing')
            med = statistics.median(times)
            result.append(dict(schedule=name, chunk=chunk or 'NA', N=n, repeat=repeat,
                               median_s=med, min_s=min(times), max_s=max(times),
                               MLUPS=updates/med))
    for r in result:
        baseline = next(x for x in result if x['N'] == r['N'] and
                        x['schedule'] == 'static' and x['chunk'] == 'NA')
        r['time_over_static'] = r['median_s']/baseline['median_s']
    with (args.directory / 'schedule.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(len(ns), 2, figsize=(10, 4*len(ns)), squeeze=False)
    colors = ['#237C80', '#62577F', '#9D4055', '#AD853B', '#6E805E']
    for i, n in enumerate(ns):
        data = [r for r in result if r['N'] == n]
        for ax, metric in zip(axes[i], ('Time (s)', 'MLUPS')):
            if metric == 'Time (s)':
                y = [r['median_s'] for r in data]
                lo = [r['min_s'] for r in data]
                hi = [r['max_s'] for r in data]
            else:
                y = [r['MLUPS'] for r in data]
                lo = [updates/r['max_s'] for r in data]
                hi = [updates/r['min_s'] for r in data]
            ax.bar(range(len(data)), y, color=colors,
                   yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]], capsize=3)
            ax.set(xticks=range(len(data)), xticklabels=SCHEDULES, ylabel=metric,
                   ylim=(0, 1.12*max(hi)), title=f'N = {n}')
            ax.tick_params(axis='x', labelrotation=25)
            ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'Row scheduling ({R} x {C}, K = {K})')
    fig.tight_layout()
    fig.savefig(args.directory / 'schedule.png', dpi=220)
    plt.close(fig)
    for r in result:
        spec = r['schedule'] + (','+r['chunk'] if r['chunk'] != 'NA' else '')
        print(f"{spec:10s} N={r['N']} median={r['median_s']:.6f}s "
              f"min={r['min_s']:.6f} max={r['max_s']:.6f} MLUPS={r['MLUPS']:.2f} "
              f"time/static={r['time_over_static']:.3f}")


if __name__ == '__main__':
    main()
