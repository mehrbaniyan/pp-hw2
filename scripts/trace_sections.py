import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

from benchmark_functional import command, parse_output, close_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    with (args.out/'functional.csv').open() as f:
        ref = next(r for r in csv.DictReader(f) if r['G'] == '2048' and
                   r['version'] == 'serial' and r['run'] == '1' and r['ok'] == '1')
    h = len(os.sched_getaffinity(0))
    ns = sorted({min(3, h), h})
    fields = ['G','N_requested','N_actual','run','section','thread','elapsed_s','ok']
    env = dict(os.environ, OMP_DYNAMIC='FALSE')
    with (args.out/'sections.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in range(1, 4):
            for n in ns:
                p = subprocess.run(command('sections', 2048, n, 1)+['--instrument'],
                                   env=env, capture_output=True, text=True, timeout=60)
                print(f'G=2048 N={n} run={run}\n{p.stdout}', end='', flush=True)
                lines = p.stdout.splitlines()
                if p.stderr:
                    print(p.stderr, flush=True)
                if len(lines) != 4 or p.returncode:
                    raise SystemExit('Instrumented run failed')
                response = parse_output(lines[0], 'sections', 2048, n, 1)
                if response['ok'] != '1' or not close_stats(response, ref):
                    raise SystemExit('Invalid section statistics')
                names = set()
                for line in lines[1:]:
                    details = dict(item.split('=', 1) for item in line.split())
                    section = details['section']
                    elapsed = float(details['elapsed_s'])
                    thread = int(details['thread'])
                    if (section not in ('average','max','total_change') or section in names or
                            not 0 <= thread < n or not math.isfinite(elapsed) or elapsed <= 0):
                        raise SystemExit('Invalid section trace')
                    names.add(section)
                    writer.writerow(dict(G=2048, N_requested=n, N_actual=n, run=run,
                                         section=section, thread=thread, elapsed_s=elapsed, ok=1))
                f.flush()


if __name__ == '__main__':
    main()
