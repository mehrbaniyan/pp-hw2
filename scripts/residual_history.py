import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

from benchmark import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = len(os.sched_getaffinity(0))
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    configs = [('serial', 1), ('critical', h), ('reduction', h)]
    paths = [args.out/f'residual_{v}.csv' for v, _ in configs]
    if any(p.exists() for p in paths):
        parser.error('Residual files exist; choose a fresh directory')
    baseline = None
    for (version, n), path in zip(configs, paths):
        cmd = [str(ROOT/'heat'), '--version', version, '--rows', '64', '--cols', '64',
               '--steps', '2000', '--tol', '0.01', '--threads', str(n), '--history', str(path)]
        p = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        if p.stderr:
            print(p.stderr.strip(), flush=True)
        print(p.stdout.strip(), flush=True)
        fields = dict(item.split('=', 1) for item in p.stdout.split())
        with path.open() as f:
            history = list(csv.DictReader(f))
        values = [float(r['residual']) for r in history]
        if (fields['ok'] != '1' or int(fields['N_actual']) != n or
            not 1 <= len(values) <= 2000 or len(values) != int(fields['K_actual']) or
            [int(r['step']) for r in history] != list(range(1, len(values)+1)) or
            not all(math.isfinite(v) and v >= 0 for v in values) or
            values[-1] != float(fields['final_residual']) or
            int(fields['converged']) != int(values[-1] <= .01) or
            any(v <= .01 for v in values[:-1]) or (values[-1] > .01 and len(values) != 2000)):
            raise SystemExit('Invalid residual trace')
        if baseline is None:
            baseline = values
        elif values != baseline:
            raise SystemExit('Residual histories differ')
    print(f'All three residual histories match ({len(baseline)} timesteps).')


if __name__ == '__main__':
    main()
