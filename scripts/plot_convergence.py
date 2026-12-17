import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timings(rows):
    if sorted(int(r['run']) for r in rows) != [1, 2, 3]:
        raise SystemExit('Expected three runs for each configuration')
    ts = [float(r['time_s']) for r in rows]
    if not all(math.isfinite(t) and t > 0 for t in ts):
        raise SystemExit('Invalid timing')
    return statistics.median(ts), min(ts), max(ts)


def valid_time(r, mode):
    return (r['ok'] == '1' and r['status'] == 'ok' and r['mode'] == mode and
            r['N_requested'] == r['N_actual'] and r['rows'] == r['cols'] and
            r['schedule'] == ('NA' if r['version'] == 'serial' else 'static') and
            r['chunk'] == 'NA' and r['tile'] == 'NA' and
            0 <= float(r['max_error']) <= 1e-10)


def key(r):
    return (r['version'], int(r.get('G', r.get('rows'))), float(r['tol']),
            int(r['N_actual']), int(r['run']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    rows = read(directory/'timings.csv')
    conv = read(directory/'convergence.csv')
    if not rows or len(rows) != len(conv) or not all(valid_time(r, 'convergence') for r in rows):
        raise SystemExit('Failed or missing measurements')
    index = {key(r): r for r in conv}
    if len(index) != len(conv) or set(index) != {key(r) for r in rows}:
        raise SystemExit('Unmatched convergence rows')
    h = max(int(r['N_actual']) for r in rows)
    ns = sorted({2, h})
    configs = [('serial', 1)] + [(v, n) for n in ns for v in ('critical', 'reduction')]
    expected = {(v, g, tol, n, run) for g in (64, 256) for tol in (0.1, 0.01)
                for v, n in configs for run in (1, 2, 3)}
    if set(index) != expected or len(rows) != len(expected):
        raise SystemExit('Missing or duplicated configuration')
    result = []
    for g in (64, 256):
        for tol in (0.1, 0.01):
            group = [r for r in rows if int(r['rows']) == g and float(r['tol']) == tol]
            work = set()
            for r in group:
                c = index[key(r)]
                residual = float(c['final_residual'])
                k = int(r['K_actual'])
                converged = int(c['converged'])
                if (r['K_requested'] != '2000' or c['ok'] != '1' or r['K_actual'] != c['K_actual'] or
                    r['max_error'] != c['max_error'] or not 1 <= k <= 2000 or
                    not math.isfinite(residual) or residual < 0 or
                    converged != int(residual <= tol) or (not converged and k != 2000)):
                    raise SystemExit('Invalid convergence row')
                work.add((k, residual, converged, int(r['repeat']), float(r['checksum'])))
            if len(work) != 1:
                raise SystemExit('Unequal work, residual or checksum; no speedup calculated')
            k, residual, converged, repeat, checksum = work.pop()
            baseline = timings([r for r in group if r['version'] == 'serial'])
            for version, n in configs:
                med, lo, hi = timings([r for r in group if r['version'] == version and int(r['N_actual']) == n])
                speedup = baseline[0]/med
                result.append(dict(G=g, tol=tol, version=version, N=n, K_actual=k,
                                   final_residual=residual, converged=converged, repeat=repeat,
                                   median_s=med, min_s=lo, max_s=hi, speedup=speedup,
                                   efficiency=speedup/n, MLUPS=(g-2)**2*k/(1e6*med),
                                   speedup_min=1 if version == 'serial' else baseline[1]/hi,
                                   speedup_max=1 if version == 'serial' else baseline[2]/lo))
    write(directory/'convergence_scaling.csv', result)
    for r in result:
        print(f"G={r['G']} tol={r['tol']} {r['version']} N={r['N']} "
              f"K={r['K_actual']} converged={r['converged']} residual={r['final_residual']:.9g} "
              f"median={r['median_s']:.9f}s min={r['min_s']:.9f} max={r['max_s']:.9f} "
              f"S={r['speedup']:.3f}")

    # Fixed-step comparison, same G, actual K, repeat count and final grid.
    controls = read(directory/'fixed_timings.csv')
    if len(controls) != 6 or not all(valid_time(r, 'fixed') for r in controls):
        raise SystemExit('Failed or missing fixed-step controls')
    cost = []
    for fixed, version, n in [('serial', 'serial', 1), ('persistent', 'reduction', h)]:
        c = [r for r in controls if r['version'] == fixed and int(r['N_actual']) == n]
        r = next(r for r in result if r['G'] == 256 and r['tol'] == .1 and
                 r['version'] == version and r['N'] == n)
        checksum = next(x['checksum'] for x in rows if x['rows'] == '256' and x['tol'] == '0.1')
        if any(x['rows'] != '256' or int(x['K_actual']) != r['K_actual'] or
               int(x['K_requested']) != r['K_actual'] or int(x['repeat']) != r['repeat'] or
               float(x['checksum']) != float(checksum) for x in c):
            raise SystemExit('Fixed-step control performs different work')
        med, lo, hi = timings(c)
        cost.append(dict(G=256, tol=.1, K_actual=r['K_actual'], N=n, repeat=r['repeat'],
                         fixed_version=fixed, convergence_version=version,
                         fixed_median_s=med, fixed_min_s=lo, fixed_max_s=hi,
                         convergence_median_s=r['median_s'], convergence_min_s=r['min_s'],
                         convergence_max_s=r['max_s'], convergence_over_fixed=r['median_s']/med))
    write(directory/'residual_cost.csv', cost)
    for r in cost:
        print(f"Matched work G=256 N={r['N']} K={r['K_actual']} "
              f"fixed={r['fixed_median_s']:.9f}s convergence={r['convergence_median_s']:.9f}s "
              f"convergence/fixed={r['convergence_over_fixed']:.3f}")

    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    colors = {'serial': '#777777', 'critical': '#9D4055', 'reduction': '#237C80'}
    for metric, filename in [('time', 'convergence_time.png'), ('speedup', 'convergence_speedup.png')]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.0))
        for ax, (g, tol) in zip(axes.flat, [(64,.1),(64,.01),(256,.1),(256,.01)]):
            group = [r for r in result if r['G'] == g and r['tol'] == tol]
            labels = ['Serial' if r['version'] == 'serial' else f"{r['version'].capitalize()}\nN={r['N']}" for r in group]
            if metric == 'time':
                y = [1000*r['median_s'] for r in group]
                lo = [1000*r['min_s'] for r in group]
                hi = [1000*r['max_s'] for r in group]
                ylabel = 'Time (ms)'
            else:
                y = [r['speedup'] for r in group]
                lo = [r['speedup_min'] for r in group]
                hi = [r['speedup_max'] for r in group]
                ylabel = 'Speedup'
                ax.axhline(1, color='black', linestyle='--', linewidth=.8)
            ax.bar(range(len(group)), y, color=[colors[r['version']] for r in group],
                   yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]], capsize=3)
            title = f'G = {g}, tol = {tol:g}, K = {group[0]["K_actual"]}'
            if not group[0]['converged']:
                title += ' (cap)'
            ax.set(xticks=range(len(group)), xticklabels=labels, ylabel=ylabel,
                   ylim=(0, 1.15*max(hi)), title=title)
            ax.tick_params(axis='x', labelsize=8)
            ax.grid(axis='y', alpha=.2)
        fig.tight_layout()
        fig.savefig(directory/filename, dpi=220)
        plt.close(fig)

    base = next(r for r in result if r['G'] == 64 and r['tol'] == .01)
    histories = []
    for version in ('serial', 'critical', 'reduction'):
        trace = read(directory/f'residual_{version}.csv')
        values = [float(r['residual']) for r in trace]
        if (len(trace) != base['K_actual'] or not all(math.isfinite(v) and v >= 0 for v in values) or
            [int(r['step']) for r in trace] != list(range(1, len(trace)+1)) or
            values[-1] != base['final_residual'] or any(v <= .01 for v in values[:-1])):
            raise SystemExit('Residual trace differs from benchmark')
        histories.append(values)
    if histories[0] != histories[1] or histories[0] != histories[2]:
        raise SystemExit('Residual histories differ')
    fig, ax = plt.subplots(figsize=(7.5, 4))
    steps = range(1, len(histories[0])+1)
    # Offset sparse markers so identical curves are visible.
    spacing = max(1, len(histories[0])//12)
    for i, (version, y) in enumerate(zip(('serial', 'critical', 'reduction'), histories)):
        ax.plot(steps, y, color=colors[version], linestyle=('-', '--', ':')[i],
                marker=('o', 's', '^')[i], markersize=4, markevery=(i*spacing//3, spacing),
                label=version.capitalize())
    ax.axhline(.01, color='#AD853B', linestyle='--', label='Tolerance 0.01')
    ax.set(xlabel='Timestep', ylabel='Maximum absolute temperature change',
           title=f'G = 64, tol = 0.01 (parallel N = {h})', yscale='log')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(directory/'residual.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
