import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark_false_sharing import ROWS, COLS, STEPS, LAYOUTS


def summarize(rows):
    threads = sorted({int(r['N_requested']) for r in rows})
    if threads not in ([1, 4], [1, 4, 8]) or len(rows) != len(COLS)*len(threads)*6:
        raise SystemExit('Expected three trials of each layout and thread count at both grids')
    result = []
    for cols in COLS:
        grid = [r for r in rows if int(r['cols']) == cols and int(r['rows']) == ROWS]
        if len(grid) != len(threads)*6 or len({(r['checksum'], r['repeat']) for r in grid}) != 1:
            raise SystemExit('Mixed or incomplete grid measurements')
        if any(r['status'] != 'ok' or r['ok'] != '1' or int(r['K']) != STEPS or
               not 0 <= float(r['max_error']) <= 1e-10 or int(r['repeat']) < 1 or
               not math.isfinite(float(r['checksum'])) for r in grid):
            raise SystemExit('Incomplete or incorrect measurements')
        for n in threads:
            found = {}
            for layout in LAYOUTS:
                runs = [r for r in grid if int(r['N_requested']) == n and r['layout'] == layout]
                if sorted(int(r['run']) for r in runs) != [1, 2, 3] or any(
                    int(r['N_actual']) != n or int(r['pitch']) != (cols+7)//8*8 or
                    int(r['block_cols']) != (cols-2)//n or
                    int(r['alignment_bytes']) != (0 if layout == 'aligned' else 32) or
                    int(r['shared_lines_per_row']) != (0 if layout == 'aligned' else n-1)
                    for r in runs
                ):
                    raise SystemExit('Unexpected thread count or cache-line geometry')
                times = [float(r['time_s']) for r in runs]
                if not all(math.isfinite(x) and x > 0 for x in times):
                    raise SystemExit('Invalid timing')
                found[layout] = statistics.median(times), min(times), max(times)
            am, al, ah = found['aligned']
            sm, sl, sh = found['split']
            updates = (ROWS-2)*(cols-2)*STEPS/1e6
            result.append(dict(rows=ROWS, cols=cols, K=STEPS, N=n,
                               repeat=int(grid[0]['repeat']), pitch=(cols+7)//8*8,
                               block_cols=(cols-2)//n, split_shared_lines_per_row=n-1,
                               aligned_median_s=am, aligned_min_s=al, aligned_max_s=ah,
                               split_median_s=sm, split_min_s=sl, split_max_s=sh,
                               aligned_MLUPS=updates/am, split_MLUPS=updates/sm,
                               split_over_aligned=sm/am, ratio_min=sl/ah, ratio_max=sh/al))
    return result


def plot(result, directory):
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ('#237C80', '#9D4055')
    for cols, color in zip(COLS, colors):
        subset = [r for r in result if r['cols'] == cols]
        x = list(range(len(subset)))
        label = f"{ROWS} × {cols}"
        for layout, style in [('aligned', '-'), ('split', '--')]:
            y = [1000*r[layout+'_median_s'] for r in subset]
            lo = [1000*r[layout+'_min_s'] for r in subset]
            hi = [1000*r[layout+'_max_s'] for r in subset]
            axes[0].errorbar(x, y, yerr=[[a-b for a,b in zip(y,lo)],
                                       [b-a for a,b in zip(y,hi)]],
                             marker='o', linestyle=style, color=color, capsize=3,
                             label=f'{label}, {layout}')
        y = [r['split_over_aligned'] for r in subset]
        lo = [r['ratio_min'] for r in subset]
        hi = [r['ratio_max'] for r in subset]
        shift = -.07 if cols == COLS[0] else .07
        axes[1].errorbar([i+shift for i in x], y,
                         yerr=[[a-b for a,b in zip(y,lo)], [b-a for a,b in zip(y,hi)]],
                         marker='o', color=color, capsize=3, label=label)
    axes[0].set(yscale='log', ylabel='Time (ms)')
    axes[1].axhline(1, color='gray', linestyle='--', linewidth=1)
    axes[1].set(ylabel='Split / aligned time', ylim=(0, None))
    threads = sorted({r['N'] for r in result})
    for ax in axes:
        ax.set_xticks(range(len(threads)), labels=threads)
        ax.set_xlabel('Threads')
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(directory/'false_sharing.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory/'timings.csv').open() as f:
        result = summarize(list(csv.DictReader(f)))
    with (args.directory/'false_sharing.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    plot(result, args.directory)
    for r in result:
        print(f"{r['rows']}x{r['cols']} N={r['N']} aligned={r['aligned_median_s']:.9f}s "
              f"split={r['split_median_s']:.9f}s ratio={r['split_over_aligned']:.3f} "
              f"({r['ratio_min']:.3f}-{r['ratio_max']:.3f})")


if __name__ == '__main__':
    main()
