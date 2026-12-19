import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_memory import load, groups, stats, save_csv, errorbars

PLACEMENTS = ['2_separate', '2_siblings', '4_separate', '4_siblings', '8_all']
LABELS = ['2 threads / 2 cores', '2 threads / 1 core', '4 threads / 4 cores',
          '4 threads / 2 cores', '8 threads / 4 cores']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    args = p.parse_args()
    out = args.out
    grouped = groups(load(out/'timings.csv'), ('rows', 'placement'))
    grids = sorted({int(g) for g, _ in grouped})
    records, comparisons = [], []
    for g in grids:
        times = {}
        repeats = set()
        checksums = set()
        for name in PLACEMENTS:
            rows = grouped[str(g), name]
            if len({(r['N_requested'], r['N_actual'], r['cores'], r['cpus']) for r in rows}) != 1:
                raise ValueError('Placement changed within a configuration')
            r = rows[0]
            if r['N_actual'] != r['N_requested'] or any(
                    int(x['K_actual']) != 100 or int(x['cols']) != g or
                    float(x['max_error']) > 1e-10 or float(x['previous_max_error']) > 1e-10
                    for x in rows):
                raise ValueError('Incorrect workload or result')
            repeats.update(x['repeat'] for x in rows)
            checksums.update(x['checksum'] for x in rows)
            t, lo, hi = times[name] = stats(rows, 'time_s')
            updates = (g-2)**2 * 100 / 1e6
            records.append(dict(G=g, K=100, placement=name, N=int(r['N_actual']),
                                cores=int(r['cores']), cpus=r['cpus'], repeat=int(r['repeat']),
                                median_s=t, min_s=lo, max_s=hi, MLUPS=updates/t,
                                MLUPS_min=updates/hi, MLUPS_max=updates/lo))
            print(f'G={g} {name}: {t:.9f}s ({lo:.9f}-{hi:.9f}) MLUPS={updates/t:.2f}')
        if len(repeats) != 1 or len(checksums) != 1:
            raise ValueError('Repeat counts or checksums differ within a grid')
        for name, a, b in [('2_separate_over_siblings', '2_siblings', '2_separate'),
                           ('4_separate_over_siblings', '4_siblings', '4_separate'),
                           ('8_over_4_separate', '4_separate', '8_all')]:
            t, lo, hi = times[a]
            u, ulo, uhi = times[b]
            comparisons.append(dict(G=g, comparison=name, speedup=t/u,
                                    speedup_min=lo/uhi, speedup_max=hi/ulo))
            print(f'G={g} {name}: {t/u:.3f}x ({lo/uhi:.3f}-{hi/ulo:.3f})')
    save_csv(out/'smt.csv', records)
    save_csv(out/'smt_comparison.csv', comparisons)

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    colors = ['#237F85', '#65A5AA', '#99394D', '#C88D96', '#6C587F']
    for name, label, color in zip(PLACEMENTS, LABELS, colors):
        rows = [r for r in records if r['placement'] == name]
        errorbars(ax, [r['G'] for r in rows], rows, 'MLUPS', label, color=color)
    ax.set(xlabel='Grid size (G)', ylabel='Million lattice updates/s', xticks=grids)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'smt.png', dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, label, color in zip(
            ['2_separate_over_siblings', '4_separate_over_siblings', '8_over_4_separate'],
            ['2 separate / 2 siblings', '4 separate / 4 siblings', '8 all / 4 separate'],
            [colors[0], colors[2], colors[4]]):
        rows = [r for r in comparisons if r['comparison'] == name]
        errorbars(ax, [r['G'] for r in rows], rows, 'speedup', label, color=color)
    ax.axhline(1, color='gray', linestyle='--', linewidth=1)
    ax.set(xlabel='Grid size (G)', ylabel='Throughput ratio', xticks=grids)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'smt_comparison.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
