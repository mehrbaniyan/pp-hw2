import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory / 'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    work = {(r['rows'], r['cols'], r['K_actual'], r['repeat']) for r in rows}
    if len(work) != 1:
        raise SystemExit('Mixed workloads')
    R, C, K, repeat = map(int, work.pop())
    ns = sorted({int(r['N_actual']) for r in rows})
    result = []
    for n in ns:
        for version in ('row', 'column'):
            runs = [r for r in rows if r['version'] == version and int(r['N_actual']) == n]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three runs for {version}, N={n}')
            times = [float(r['time_s']) for r in runs]
            med = statistics.median(times)
            result.append(dict(version=version, N=n, repeat=repeat, median_s=med,
                               min_s=min(times), max_s=max(times),
                               MLUPS=(R-2)*(C-2)*K/1e6/med))
    for r in result:
        row = next(x for x in result if x['version'] == 'row' and x['N'] == r['N'])
        r['time_over_row'] = r['median_s']/row['median_s']
    with (args.directory / 'loop.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    updates = (R-2)*(C-2)*K/1e6
    for version, color, shift in [('row', '#237C80', -.19), ('column', '#9D4055', .19)]:
        data = [r for r in result if r['version'] == version]
        x = [i+shift for i in range(len(ns))]
        for ax, metric in zip(axes, ('time', 'MLUPS')):
            if metric == 'time':
                y = [r['median_s'] for r in data]
                lo = [r['min_s'] for r in data]
                hi = [r['max_s'] for r in data]
            else:
                y = [r['MLUPS'] for r in data]
                lo = [updates/r['max_s'] for r in data]
                hi = [updates/r['min_s'] for r in data]
            ax.bar(x, y, width=.34, color=color, label=version.capitalize(),
                   yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]], capsize=3)
            ax.set(xticks=range(len(ns)), xticklabels=ns, xlabel='Threads (N)')
            ax.grid(axis='y', alpha=.2)
    axes[0].set_ylim(0, 1.10*max(r['max_s'] for r in result))
    axes[1].set_ylim(0, 1.10*max(updates/r['min_s'] for r in result))
    axes[0].set_ylabel('Time (s)')
    axes[1].set_ylabel('MLUPS')
    for ax in axes:
        ax.legend()
    fig.suptitle(f'Loop order ({R} x {C}, K = {K})')
    fig.tight_layout()
    fig.savefig(args.directory / 'loop.png', dpi=220)
    plt.close(fig)
    for r in result:
        print(f"{r['version']:6s} N={r['N']} median={r['median_s']:.6f}s "
              f"min={r['min_s']:.6f} max={r['max_s']:.6f} MLUPS={r['MLUPS']:.2f} "
              f"time/row={r['time_over_row']:.3f}")


if __name__ == '__main__':
    main()
