import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDS = {
    'original': ROOT/'heat',
    'modular': ROOT/'modular/build/heat',
    'lto': ROOT/'modular/build/heat_lto',
}
FIELDS = ('build,workload,G,K,N_requested,N_actual,version,tile,repeat,run,time_s,'
          'checksum,max_error,previous_max_error,avg,max_temp,total_change,ok,status').split(',')


def cases(grids, diagnostic_grid):
    result = []
    for g in grids:
        for version, n in [('serial', 1), ('persistent', 4), ('persistent', 8)]:
            result.append(('solver', g, version, n, 'NA'))
    for version, tile in [('row', 'NA'), ('tiled', '32')]:
        result.append(('solver', grids[-1], version, 8, tile))
    for version, n in [('serial', 1), ('data', 8), ('sections', 3), ('fused', 8)]:
        result.append(('diagnostic', diagnostic_grid, version, n, 'NA'))
    return result


def measure(build, case, repeat, run):
    workload, g, version, n, tile = case
    row = dict.fromkeys(FIELDS, 'NA')
    row.update(build=build, workload=workload, G=g, K=100 if workload=='solver' else 'NA',
               N_requested=n, version=version, tile=tile, repeat=repeat, run=run,
               ok=0, status='failed')
    cmd = [str(BUILDS[build])]
    if workload == 'diagnostic':
        cmd += ['--diagnostic']
    cmd += ['--rows', str(g), '--cols', str(g), '--version', version,
            '--threads', str(n), '--repeat', str(repeat)]
    if workload == 'solver':
        cmd += ['--steps', '100']
        if tile != 'NA':
            cmd += ['--tile', tile]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if p.stderr:
        print(p.stderr, end='', flush=True)
    try:
        f = dict(x.split('=', 1) for x in p.stdout.split())
        for key in ('N_actual', 'time_s', 'checksum', 'max_error', 'previous_max_error',
                    'avg', 'max_temp', 'total_change'):
            row[key] = f.get(key, 'NA')
        ok = (p.returncode == 0 and f['ok'] == '1' and f['version'] == version
              and int(f['rows']) == int(f['cols']) == g
              and int(f['N_requested']) == int(f['N_actual']) == n
              and int(f['repeat']) == repeat
              and math.isfinite(float(f['time_s'])) and float(f['time_s']) > 0)
        if workload == 'solver':
            ok = (ok and int(f['K_actual']) == 100
                  and f['schedule'] == ('NA' if version == 'serial' else 'static')
                  and f['chunk'] == 'NA' and f.get('tile', 'NA') == tile
                  and math.isfinite(float(f['checksum']))
                  and 0 <= float(f['max_error']) <= 1e-10
                  and 0 <= float(f['previous_max_error']) <= 1e-10)
        else:
            ok = ok and all(math.isfinite(float(f[k])) for k in ('avg','max_temp','total_change'))
        if ok:
            row.update(ok=1, status='ok')
    except (KeyError, ValueError):
        pass
    return row


def agrees(row, ref):
    if row['workload'] == 'solver':
        return float(row['checksum']) == float(ref['checksum'])
    return all(math.isclose(float(row[k]), float(ref[k]), rel_tol=1e-10, abs_tol=1e-10)
               for k in ('avg','max_temp','total_change'))


def record(writer, handle, row, ref):
    if row['ok'] == 1 and ref is not None and not agrees(row, ref):
        row.update(ok=0, status='mismatch')
    writer.writerow(row)
    handle.flush()
    print(' '.join(f'{k}={v}' for k,v in row.items() if v != 'NA'), flush=True)
    if row['ok'] != 1:
        raise SystemExit('Validation failed; retain the logs.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'results/modular')
    p.add_argument('--grids', type=int, nargs=2, default=[256,1024])
    p.add_argument('--diagnostic-grid', type=int, default=2048)
    p.add_argument('--target', type=float, default=.35)
    args = p.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 8 or not 3 <= args.grids[0] < args.grids[1] or args.diagnostic_grid < 3 or not 0 < args.target <= 5:
        p.error('Invalid workload, affinity or timing target')
    if any(not os.access(path, os.X_OK) for path in BUILDS.values()):
        p.error('Build all three executables first')
    args.out.mkdir(parents=True, exist_ok=True)
    warm, timings = args.out/'warmup.csv', args.out/'timings.csv'
    if warm.exists() or timings.exists():
        p.error('Existing measurements; choose a fresh output directory')
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    print('Allowed CPUs:', cpus, flush=True)
    for k in ('OMP_DYNAMIC','OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY'):
        print(f'{k}={os.environ.get(k,"unset")}', flush=True)
    with warm.open('x',newline='') as w, timings.open('x',newline='') as m:
        ww = csv.DictWriter(w,fieldnames=FIELDS)
        mw = csv.DictWriter(m,fieldnames=FIELDS)
        ww.writeheader()
        mw.writeheader()
        for case in cases(args.grids, args.diagnostic_grid):
            ref = None
            times = []
            order = list(BUILDS)
            for build in order:
                row = measure(build,case,1,0)
                record(ww,w,row,ref)
                if ref is None:
                    ref = row
                times.append(float(row['time_s']))
            repeat = max(1,min(math.ceil(args.target/min(times)),math.floor(12/max(times))))
            print(f'{case}: common repeat count {repeat}',flush=True)
            for run in range(1,4):
                # Rotate build order so each build appears once in each position.
                for build in order[run-1:]+order[:run-1]:
                    record(mw,m,measure(build,case,repeat,run),ref)


if __name__ == '__main__':
    main()
