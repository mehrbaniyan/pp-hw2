import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GRIDS = (48, 192, 768)
VERSIONS = ('serial', 'persistent', 'adaptive')


def summarize(rows):
    if len(rows) != len(GRIDS)*len(VERSIONS)*3 or any(
        r['ok'] != '1' or r['status'] != 'ok' or r['mode'] != 'fixed' or
        r['K_requested'] != '100' or r['K_actual'] != '100' or
        r['tile'] != 'NA' or r['chunk'] != 'NA' or
        not 0 <= float(r['max_error']) <= 1e-10 for r in rows
    ):
        raise SystemExit('Incomplete or failed measurements')
    if {int(r['rows']) for r in rows} != set(GRIDS):
        raise SystemExit('Expected the three held-out grid sizes')
    ns = {int(r['N_requested']) for r in rows if r['version'] == 'persistent'}
    if len(ns) != 1 or min(ns) < 2:
        raise SystemExit('Expected one parallel thread count')
    h = ns.pop()
    thresholds = {int(r['threshold']) for r in rows if r['version'] == 'adaptive'}
    if len(thresholds) != 1 or not thresholds <= {0, 16, 32, 64, 128, 256, 512, 1024}:
        raise SystemExit('Expected one frozen threshold in the timing CSV')
    threshold = thresholds.pop()
    result = []
    for g in GRIDS:
        subset = [r for r in rows if int(r['rows']) == g]
        workload = {(r['cols'], r['repeat'], r['checksum']) for r in subset}
        if len(subset) != 9 or len(workload) != 1:
            raise SystemExit(f'Mixed or incomplete workload at G={g}')
        cols, repeat, checksum = workload.pop()
        if int(cols) != g or not math.isfinite(float(checksum)):
            raise SystemExit('Expected square grids and a finite checksum')
        chosen = 'serial' if threshold == 0 or g < threshold else 'persistent'
        found = {}
        for v in VERSIONS:
            runs = [r for r in subset if r['version'] == v]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3]:
                raise SystemExit(f'Expected three runs for G={g}, {v}')
            path = chosen if v == 'adaptive' else v
            n_requested = 1 if v == 'serial' else h
            n_actual = 1 if path == 'serial' else h
            schedule = 'NA' if path == 'serial' else 'static'
            if any(int(r['N_requested']) != n_requested or int(r['N_actual']) != n_actual or
                   r['schedule'] != schedule or
                   (v == 'adaptive' and (r['selected'] != chosen or int(r['threshold']) != threshold))
                   for r in runs):
                raise SystemExit(f'Unexpected execution path or team size at G={g}, {v}')
            times = [float(r['time_s']) for r in runs]
            if not all(math.isfinite(x) and x > 0 for x in times):
                raise SystemExit('Invalid timing')
            found[v] = statistics.median(times), min(times), max(times)
        sm, sl, sh = found['serial']
        pm, pl, ph = found['persistent']
        am, al, ah = found['adaptive']
        updates = (g-2)**2*100/1e6
        row = dict(G=g, K=100, H=h, threshold=threshold, selected=chosen,
                   adaptive_N_actual=1 if chosen == 'serial' else h, repeat=int(repeat))
        for v, (med, lo, hi) in found.items():
            row.update({v+'_median_s': med, v+'_min_s': lo, v+'_max_s': hi,
                        v+'_MLUPS': updates/med})
        best = 'serial' if sm <= pm else 'persistent'
        row.update(persistent_speedup=sm/pm, persistent_speedup_min=sl/ph,
                   persistent_speedup_max=sh/pl,
                   adaptive_speedup=sm/am, adaptive_speedup_min=sl/ah,
                   adaptive_speedup_max=sh/al, best_baseline=best,
                   adaptive_over_best=am/min(sm, pm),
                   adaptive_over_selected=am/found[chosen][0])
        result.append(row)
    return result


def plot(result, directory):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = list(range(len(result)))
    styles = [('serial', 'Serial', '#777777'),
              ('persistent', f"Persistent (N={result[0]['H']})", '#9D4055'),
              ('adaptive', 'Adaptive', '#237C80')]
    for j, (v, label, color) in enumerate(styles):
        y = [1000*r[v+'_median_s'] for r in result]
        lo = [1000*r[v+'_min_s'] for r in result]
        hi = [1000*r[v+'_max_s'] for r in result]
        axes[0].errorbar([i + (j-1)*.12 for i in x], y,
                         yerr=[[a-b for a,b in zip(y,lo)],
                               [b-a for a,b in zip(y,hi)]],
                         marker='o', color=color, capsize=3, linestyle='none', label=label)
        if v != 'serial':
            y = [r[v+'_speedup'] for r in result]
            lo = [r[v+'_speedup_min'] for r in result]
            hi = [r[v+'_speedup_max'] for r in result]
            axes[1].errorbar([i+(j-1.5)*.12 for i in x], y,
                             yerr=[[a-b for a,b in zip(y,lo)],
                                   [b-a for a,b in zip(y,hi)]],
                             marker='o', color=color, capsize=3, linestyle='none', label=label)
    axes[0].set(yscale='log', ylabel='Time (ms)')
    axes[1].axhline(1, color='gray', linestyle='--', linewidth=1, label='Serial baseline')
    axes[1].set(ylabel='Speedup', ylim=(0, None))
    for ax in axes:
        ax.set_xticks(x, labels=[f"{r['G']}\n({r['selected']})" for r in result])
        ax.set_xlabel('Grid size (adaptive selection)')
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(directory/'adaptive.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    result = summarize(rows)
    with (args.directory/'adaptive.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plot(result, args.directory)
    for r in result:
        print(f"G={r['G']} selected={r['selected']} "
              f"serial={r['serial_median_s']:.9f}s persistent={r['persistent_median_s']:.9f}s "
              f"adaptive={r['adaptive_median_s']:.9f}s "
              f"S={r['adaptive_speedup']:.3f} "
              f"best baseline={r['best_baseline']} adaptive/best={r['adaptive_over_best']:.3f}")


if __name__ == '__main__':
    main()
