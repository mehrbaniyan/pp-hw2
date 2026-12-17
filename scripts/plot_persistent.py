import argparse
import csv
import math
import statistics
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
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' or
                       r['N_requested'] != r['N_actual'] or r['schedule'] != 'static' or
                       r['chunk'] != 'NA' or r['tile'] != 'NA' or r['mode'] != 'fixed'
                       for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    grids = sorted({int(r['rows']) for r in rows})
    ns = sorted({int(r['N_actual']) for r in rows})
    versions = ('row', 'persistent')
    result = []
    for g in grids:
        grid_rows = [r for r in rows if int(r['rows']) == g]
        work = {(r['cols'], r['K_actual'], r['repeat'], r['checksum']) for r in grid_rows}
        if len(work) != 1 or len(grid_rows) != len(ns)*len(versions)*3:
            raise SystemExit('Mixed or incomplete workload')
        C, K, repeat, checksum = work.pop()
        C, K, repeat = map(int, (C, K, repeat))
        if C != g:
            raise SystemExit('Expected square benchmark grids')
        updates = (g-2)*(C-2)*K/1e6
        for n in ns:
            data = dict(G=g, K=K, N=n, repeat=repeat)
            for version, label in zip(versions, ('repeated', 'persistent')):
                runs = [r for r in grid_rows if int(r['N_actual']) == n and r['version'] == version]
                if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                    raise SystemExit('Expected three runs for each version')
                times = [float(r['time_s']) for r in runs]
                if not all(math.isfinite(t) and t > 0 for t in times):
                    raise SystemExit('Invalid timing')
                med = statistics.median(times)
                data.update({label+'_median_s': med, label+'_min_s': min(times),
                             label+'_max_s': max(times), label+'_MLUPS': updates/med})
            data['repeated_over_persistent'] = data['repeated_median_s']/data['persistent_median_s']
            result.append(data)
    with (args.directory/'persistent.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(len(grids), 3, figsize=(11, 3.2*len(grids)), squeeze=False)
    colors = ('#237C80', '#9D4055')
    for i, g in enumerate(grids):
        group = [r for r in result if r['G'] == g]
        updates = (g-2)**2*group[0]['K']/1e6
        for j, metric in enumerate(('Time (ms)', 'MLUPS')):
            ax = axes[i, j]
            upper = []
            for v, label, offset, color in zip(('repeated', 'persistent'),
                                                ('Repeated', 'Persistent'),
                                                (-.19, .19), colors):
                if j == 0:
                    y = [1000*r[v+'_median_s'] for r in group]
                    lo = [1000*r[v+'_min_s'] for r in group]
                    hi = [1000*r[v+'_max_s'] for r in group]
                else:
                    y = [r[v+'_MLUPS'] for r in group]
                    lo = [updates/r[v+'_max_s'] for r in group]
                    hi = [updates/r[v+'_min_s'] for r in group]
                upper.extend(hi)
                ax.bar([x+offset for x in range(len(ns))], y, width=.36, color=color,
                       yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]],
                       capsize=3, label=label)
            ax.set(xticks=range(len(ns)), xticklabels=ns, xlabel='Threads',
                   ylabel=metric, title=f'G = {g}', ylim=(0, 1.12*max(upper)))
            ax.grid(axis='y', alpha=.2)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
        ax = axes[i, 2]
        ratio = [r['repeated_over_persistent'] for r in group]
        lo = [r['repeated_min_s']/r['persistent_max_s'] for r in group]
        hi = [r['repeated_max_s']/r['persistent_min_s'] for r in group]
        ax.bar(range(len(ns)), ratio, color='#AD853B',
               yerr=[[a-b for a,b in zip(ratio,lo)], [b-a for a,b in zip(ratio,hi)]],
               capsize=3)
        ax.axhline(1, color='black', linestyle='--', linewidth=.8)
        ax.set(xticks=range(len(ns)), xticklabels=ns, xlabel='Threads',
               ylabel='Repeated / persistent', title=f'G = {g}',
               ylim=(0, 1.12*max([1]+hi)))
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(args.directory/'persistent.png', dpi=220)
    plt.close(fig)
    for r in result:
        print(f"G={r['G']} N={r['N']} repeated={r['repeated_median_s']:.9f}s "
              f"persistent={r['persistent_median_s']:.9f}s "
              f"MLUPS={r['repeated_MLUPS']:.2f}/{r['persistent_MLUPS']:.2f} "
              f"repeated/persistent={r['repeated_over_persistent']:.3f}")


if __name__ == '__main__':
    main()
