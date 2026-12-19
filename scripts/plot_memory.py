import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['ok'] != '1' or r['status'] != 'ok' for r in rows):
        raise ValueError(f'Incomplete or failed sweep: {path}')
    return rows


def groups(rows, keys):
    result = {}
    for r in rows:
        result.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, group in result.items():
        if sorted(int(r['run']) for r in group) != [1, 2, 3] or len({r['repeat'] for r in group}) != 1:
            raise ValueError(f'Incomplete trials: {key}')
    return result


def stats(rows, field):
    values = [float(r[field]) for r in rows]
    return median(values), min(values), max(values)


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def errorbars(ax, x, rows, key, label=None, **kwargs):
    y = [r[key] for r in rows]
    low = [r[key]-r[key+'_min'] for r in rows]
    high = [r[key+'_max']-r[key] for r in rows]
    ax.errorbar(x, y, yerr=[low, high], capsize=3, marker='o', label=label, **kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    args = p.parse_args()
    out = args.out
    bg = groups(load(out/'bandwidth_timings.csv'), ('elements', 'N_requested'))
    bandwidth = []
    if len({e for e, n in bg}) != 1:
        raise ValueError('Bandwidth sweep must use the same array size')
    for (e, n), rows in sorted(bg.items(), key=lambda item: int(item[0][1])):
        b, lo, hi = stats(rows, 'GBps')
        t, tlo, thi = stats(rows, 'time_s')
        bandwidth.append(dict(elements=int(e), N=int(n), repeat=int(rows[0]['repeat']),
                              median_s=t, min_s=tlo, max_s=thi, GBps=b, GBps_min=lo, GBps_max=hi))
        print(f'Bandwidth N={n}: {b:.3f} GB/s ({lo:.3f}-{hi:.3f})')
    save_csv(out/'bandwidth.csv', bandwidth)

    hg = groups(load(out/'timings.csv'), ('rows', 'version', 'N_requested'))
    grids = sorted({int(g) for g, v, n in hg})
    ns = sorted({int(n) for g, v, n in hg if v == 'persistent'})
    heat = []
    for g in grids:
        baseline = stats(hg[str(g), 'serial', '1'], 'time_s')
        for v, n in [('serial', 1), *[('persistent', n) for n in ns]]:
            rows = hg[str(g), v, str(n)]
            t, lo, hi = stats(rows, 'time_s')
            updates = (g-2)**2 * int(rows[0]['K_actual'])
            s, slo, shi = (1., 1., 1.) if v == 'serial' else (baseline[0]/t, baseline[1]/hi, baseline[2]/lo)
            heat.append(dict(G=g, K=int(rows[0]['K_actual']), buffer_MiB=16*g*g/2**20,
                             version=v, N=n, repeat=int(rows[0]['repeat']),
                             median_s=t, min_s=lo, max_s=hi, speedup=s, speedup_min=slo, speedup_max=shi,
                             MLUPS=updates/t/1e6, MLUPS_min=updates/hi/1e6, MLUPS_max=updates/lo/1e6))
            print(f'G={g} {v} N={n}: {t:.9f}s S={s:.3f} MLUPS={heat[-1]["MLUPS"]:.2f}')
    save_csv(out/'memory.csv', heat)

    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    errorbars(ax, [r['N'] for r in bandwidth], bandwidth, 'GBps', color='#237F85')
    ax.set(xlabel='Threads (N)', ylabel='Logical bandwidth (GB/s)', xticks=[r['N'] for r in bandwidth],
           title='Streaming triad (two reads + one write)')
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'bandwidth.png', dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    colors = ['#555555', '#237F85', '#99394D', '#B38B39', '#6C587F']
    for j, (v, n) in enumerate([('serial', 1), *[('persistent', n) for n in ns]]):
        rows = [r for r in heat if r['version'] == v and r['N'] == n]
        x = [r['buffer_MiB'] for r in rows]
        label = 'Serial' if v == 'serial' else f'Persistent N={n}'
        for ax, key in zip(axes, ('speedup', 'MLUPS')):
            errorbars(ax, x, rows, key, label, color=colors[j % len(colors)])
    for ax, ylabel in zip(axes, ('Speedup over serial', 'Million lattice updates/s')):
        ax.axvline(8, linestyle='--', color='gray', linewidth=1, label='Reported L3 = 8 MiB')
        ax.set(xlabel='Two-buffer footprint (MiB)', ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'memory.png', dpi=220)
    plt.close(fig)

    # The existing scaling profiler can be applied separately to each grid.
    profiles = []
    for g in grids:
        path = out/'perf'/str(g)/'counters.csv'
        if not path.exists():
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if sorted(int(r['run']) for r in rows) != [1, 2, 3]:
            raise ValueError(f'Incomplete profiles: {path}')
        if any(r['status'] not in ('ok', 'partial') for r in rows):
            raise ValueError(f'Failed profiles: {path}')
        row = dict(G=g, buffer_MiB=16*g*g/2**20, N=int(rows[0]['N']))
        for key in ('IPC', 'cache_misses_per_update', 'L1_misses_per_update'):
            values = [float(r[key]) for r in rows if r.get(key, 'NA') != 'NA']
            row[key] = median(values) if len(values) == 3 else 'NA'
        profiles.append(row)
    if profiles:
        save_csv(out/'memory_counters.csv', profiles)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, key, ylabel in zip(axes, ('IPC', 'cache_misses_per_update', 'L1_misses_per_update'),
                                  ('IPC', 'Generic misses / update', 'L1 load misses / update')):
            x = [r['buffer_MiB'] for r in profiles if r[key] != 'NA']
            y = [r[key] for r in profiles if r[key] != 'NA']
            ax.plot(x, y, marker='o', color='#237F85')
            ax.axvline(8, linestyle='--', color='gray', linewidth=1)
            ax.set(xlabel='Two-buffer footprint (MiB)', ylabel=ylabel)
            ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(out/'memory_counters.png', dpi=220)
        plt.close(fig)


if __name__ == '__main__':
    main()
