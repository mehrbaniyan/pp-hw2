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
    versions = ('persistent', 'persistent_explicit')
    labels = ('implicit', 'explicit')
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' or
                       r['version'] not in versions or
                       r['N_requested'] != r['N_actual'] or
                       r['K_requested'] != r['K_actual'] or
                       r['schedule'] != 'static' or r['chunk'] != 'NA' or
                       r['tile'] != 'NA' or r['mode'] != 'fixed' or
                       not 0 <= float(r['max_error']) <= 1e-10
                       for r in rows):
        raise SystemExit('Incomplete or failed measurements')
    result = []
    grids = sorted({int(r['rows']) for r in rows})
    ns = sorted({int(r['N_actual']) for r in rows})
    for g in grids:
        group = [r for r in rows if int(r['rows']) == g]
        workloads = {(r['cols'], r['K_actual'], r['repeat'], r['checksum']) for r in group}
        if len(workloads) != 1 or len(group) != len(ns)*len(versions)*3:
            raise SystemExit('Mixed or incomplete workload')
        C, K, repeat, checksum = workloads.pop()
        C, K, repeat = map(int, (C, K, repeat))
        if C != g or not math.isfinite(float(checksum)):
            raise SystemExit('Invalid benchmark grid or checksum')
        updates = (g-2)*(C-2)*K/1e6
        for n in ns:
            data = dict(G=g, K=K, N=n, repeat=repeat)
            for version, label in zip(versions, labels):
                runs = [r for r in group if r['version'] == version and int(r['N_actual']) == n]
                if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                    raise SystemExit('Expected three runs for each version')
                times = [float(r['time_s']) for r in runs]
                if not all(math.isfinite(t) and t > 0 for t in times):
                    raise SystemExit('Invalid timing')
                med = statistics.median(times)
                data.update({label+'_median_s': med, label+'_min_s': min(times),
                             label+'_max_s': max(times), label+'_MLUPS': updates/med})
            data['explicit_over_implicit'] = data['explicit_median_s']/data['implicit_median_s']
            result.append(data)

    with (args.directory/'barrier.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)

    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(len(grids), 2, figsize=(8.5, 3.2*len(grids)), squeeze=False)
    for i, g in enumerate(grids):
        group = [r for r in result if r['G'] == g]
        updates = (g-2)**2*group[0]['K']/1e6
        for j, metric in enumerate(('Time (ms)', 'MLUPS')):
            ax = axes[i, j]
            upper = []
            for label, offset, color in zip(labels, (-.19, .19), ('#237C80', '#9D4055')):
                if j == 0:
                    y = [1000*r[label+'_median_s'] for r in group]
                    lo = [1000*r[label+'_min_s'] for r in group]
                    hi = [1000*r[label+'_max_s'] for r in group]
                else:
                    y = [r[label+'_MLUPS'] for r in group]
                    lo = [updates/r[label+'_max_s'] for r in group]
                    hi = [updates/r[label+'_min_s'] for r in group]
                upper.extend(hi)
                ax.bar([x+offset for x in range(len(ns))], y, width=.36, color=color,
                       yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]],
                       capsize=3, label=label.capitalize())
            ax.set(xticks=range(len(ns)), xticklabels=ns, xlabel='Threads',
                   ylabel=metric, title=f'G = {g}', ylim=(0, 1.15*max(upper)))
            ax.grid(axis='y', alpha=.2)
            if i == 0 and j == 0:
                ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.directory/'barrier.png', dpi=220)
    plt.close(fig)
    for r in result:
        print(f"G={r['G']} N={r['N']} implicit={r['implicit_median_s']:.9f}s "
              f"explicit={r['explicit_median_s']:.9f}s "
              f"MLUPS={r['implicit_MLUPS']:.2f}/{r['explicit_MLUPS']:.2f} "
              f"explicit/implicit={r['explicit_over_implicit']:.3f}")


if __name__ == '__main__':
    main()
