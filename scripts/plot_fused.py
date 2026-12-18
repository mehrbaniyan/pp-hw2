import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark_functional import GRIDS
from plot_functional import summarize


def compare(rows):
    data = summarize(rows, fused=True)
    result = []
    for g in GRIDS:
        group = [r for r in data if r['G'] == g]
        serial = next(r for r in group if r['version'] == 'serial')
        ns = sorted({r['N'] for r in group if r['version'] == 'data'})
        for n in ns:
            matched = {r['version']: r for r in group if r['N'] == n}
            a, b = matched['data'], matched['fused']
            am, al, ah = (a[k] for k in ('median_s','min_s','max_s'))
            bm, bl, bh = (b[k] for k in ('median_s','min_s','max_s'))
            result.append(dict(G=g, N=n, repeat=a['repeat'],
                               serial_median_s=serial['median_s'],
                               data_median_s=am, data_min_s=al, data_max_s=ah,
                               fused_median_s=bm, fused_min_s=bl, fused_max_s=bh,
                               data_speedup=a['speedup'], fused_speedup=b['speedup'],
                               data_efficiency=a['efficiency'], fused_efficiency=b['efficiency'],
                               speedup_over_data=am/bm,
                               speedup_over_data_min=al/bh, speedup_over_data_max=ah/bl))
    return result


def plot(result, directory):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    styles = [('data', 'Three-pass data', '#237C80', 'o'),
              ('fused', 'Fused', '#9D4055', 's')]
    for ax, g in zip(axes, GRIDS):
        sub = [r for r in result if r['G'] == g]
        ns = [r['N'] for r in sub]
        ax.axhline(1000*sub[0]['serial_median_s'], color='gray', ls='--', label='Serial median')
        for v, label, color, marker in styles:
            y, lo, hi = [[1000*r[v+'_'+k] for r in sub] for k in ('median_s','min_s','max_s')]
            ax.errorbar(ns, y, yerr=[[a-b for a,b in zip(y,lo)],
                                     [b-a for a,b in zip(y,hi)]],
                         color=color, marker=marker, capsize=3, label=label)
        ax.set(title=f'G = {g}', xlabel='Threads (N)', xticks=ns, yscale='log')
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Time (ms)')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory/'fused_time.png', dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, g in zip(axes, GRIDS):
        sub = [r for r in result if r['G'] == g]
        ns = [r['N'] for r in sub]
        y, lo, hi = [[r[k] for r in sub] for k in ('speedup_over_data','speedup_over_data_min','speedup_over_data_max')]
        ax.axhline(1, color='gray', ls='--', lw=1, label='Three-pass reference')
        ax.errorbar(ns, y, yerr=[[a-b for a,b in zip(y,lo)],
                                 [b-a for a,b in zip(y,hi)]],
                     color='#9D4055', marker='s', capsize=3, label='Fused speedup')
        ax.set(title=f'G = {g}', xlabel='Threads (N)', xticks=ns, ylim=(0, 1.07*max(r['speedup_over_data_max'] for r in result)))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Three-pass / fused time')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory/'fused_speedup.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'functional.csv').open() as f:
        result = compare(list(csv.DictReader(f)))
    with (args.directory/'fused.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plot(result, args.directory)
    for r in result:
        print(f"G={r['G']} N={r['N']} data={r['data_median_s']:.9f}s "
              f"fused={r['fused_median_s']:.9f}s gain={r['speedup_over_data']:.3f} "
              f"({r['speedup_over_data_min']:.3f}-{r['speedup_over_data_max']:.3f})")


if __name__ == '__main__':
    main()
