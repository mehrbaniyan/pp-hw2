import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT_FIELDS = ('version,rows,cols,K_requested,K_actual,N_requested,N_actual,schedule,chunk,tile,'
               'mode,tol,repeat,run,time_s,checksum,max_error,previous_max_error,ok,status').split(',')
BW_FIELDS = 'elements,N_requested,N_actual,repeat,run,time_s,GBps,checksum,max_error,ok,status'.split(',')


def run_command(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode or p.stderr:
        print(p.stderr, end='', flush=True)
    try:
        fields = dict(v.split('=', 1) for v in p.stdout.split())
    except ValueError:
        fields = {}
    return p.returncode, fields


def valid_number(value, positive=False):
    x = float(value)
    return math.isfinite(x) and (x > 0 if positive else True)


def heat_measure(g, config, repeat, run):
    version, n = config
    schedule = 'NA' if version == 'serial' else 'static'
    row = dict.fromkeys(HEAT_FIELDS, 'NA')
    row.update(version=version, rows=g, cols=g, K_requested=100, N_requested=n,
               schedule=schedule, mode='fixed', repeat=repeat, run=run, ok=0, status='failed')
    cmd = [str(ROOT/'heat'), '--version', version, '--rows', str(g), '--cols', str(g),
           '--steps', '100', '--threads', str(n), '--repeat', str(repeat)]
    code, f = run_command(cmd)
    for key in ('K_actual', 'N_actual', 'time_s', 'checksum', 'max_error', 'previous_max_error'):
        row[key] = f.get(key, 'NA')
    try:
        ok = (code == 0 and f['ok'] == '1' and f['version'] == version and
              int(f['rows']) == int(f['cols']) == g and int(f['K_actual']) == 100 and
              int(f['N_requested']) == int(f['N_actual']) == n and int(f['repeat']) == repeat and
              f['schedule'] == schedule and f['chunk'] == 'NA' and valid_number(f['time_s'], True) and
              valid_number(f['checksum']) and 0 <= float(f['max_error']) <= 1e-10 and
              0 <= float(f['previous_max_error']) <= 1e-10)
        if ok:
            row.update(ok=1, status='ok')
    except (KeyError, ValueError):
        pass
    return row


def bandwidth_measure(binary, elements, n, repeat, run):
    row = dict.fromkeys(BW_FIELDS, 'NA')
    row.update(elements=elements, N_requested=n, repeat=repeat, run=run, ok=0, status='failed')
    code, f = run_command([str(binary), str(elements), str(n), str(repeat)])
    for key in ('N_actual', 'time_s', 'GBps', 'checksum', 'max_error'):
        row[key] = f.get(key, 'NA')
    try:
        ok = (code == 0 and f['ok'] == '1' and int(f['elements']) == elements and
              int(f['N_requested']) == int(f['N_actual']) == n and int(f['repeat']) == repeat and
              valid_number(f['time_s'], True) and valid_number(f['GBps'], True) and
              valid_number(f['checksum']) and float(f['max_error']) == 0)
        if ok:
            row.update(ok=1, status='ok')
    except (KeyError, ValueError):
        pass
    return row


def record(writer, handle, row):
    writer.writerow(row)
    handle.flush()
    print(' '.join(f'{key}={value}' for key, value in row.items() if value != 'NA'), flush=True)
    if row['ok'] != 1:
        raise SystemExit('Measurement failed. Keep the logs and check the error.')


def sweep(warm, measured, fields, groups, target, warm_repeat):
    with warm.open('x', newline='') as w, measured.open('x', newline='') as m:
        ww, mw = csv.DictWriter(w, fieldnames=fields), csv.DictWriter(m, fieldnames=fields)
        ww.writeheader()
        mw.writeheader()
        for label, configs, measure in groups:
            times = []
            checksum = None
            for config in configs:
                row = measure(config, warm_repeat, 0)
                record(ww, w, row)
                times.append(float(row['time_s']))
                if checksum is None:
                    checksum = float(row['checksum'])
                if float(row['checksum']) != checksum:
                    raise SystemExit('Checksums differ in warm-ups')
            repeat = max(1, min(math.ceil(target/min(times)), math.floor(12/max(times))))
            print(f'{label}: common repeat count {repeat}', flush=True)
            # Reverse order in the second trial to reduce systematic order effects.
            batch_checksum = None
            for run in range(1, 4):
                for config in (configs if run != 2 else reversed(configs)):
                    row = measure(config, repeat, run)
                    record(mw, m, row)
                    if batch_checksum is None:
                        batch_checksum = float(row['checksum'])
                    if float(row['checksum']) != batch_checksum:
                        raise SystemExit('Checksums differ in measured runs')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'results/memory')
    p.add_argument('--bandwidth', type=Path, required=True)
    p.add_argument('--grids', type=int, nargs='+', default=[512, 640, 704, 768, 896, 1024])
    p.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--elements', type=int, default=8388608)
    p.add_argument('--target', type=float, default=.35)
    args = p.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    ns = sorted(set(args.threads))
    if min(ns) != 1 or max(ns) > len(cpus) or min(args.grids) < 3 or args.elements < 1 or not 0 < args.target <= 5:
        p.error('Invalid workload or affinity')
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    args.out.mkdir(parents=True, exist_ok=True)
    files = [args.out/name for name in ('bandwidth_warmup.csv', 'bandwidth_timings.csv', 'warmup.csv', 'timings.csv')]
    if any(f.exists() for f in files):
        p.error('Existing measurements; choose a new output directory')
    print('Allowed CPUs:', cpus, flush=True)
    for key in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{key}={os.environ.get(key, "unset")}', flush=True)
    print(f'Bandwidth: {args.elements} elements, three arrays, {24*args.elements/2**20:.2f} MiB total', flush=True)
    sweep(*files[:2], BW_FIELDS, [('Bandwidth', ns, lambda n,r,i:
          bandwidth_measure(args.bandwidth.resolve(), args.elements, n, r, i))], args.target, 8)
    configs = [('serial', 1)] + [('persistent', n) for n in ns]
    groups = [(f'G={g}', configs, lambda cfg,r,i,g=g: heat_measure(g, cfg, r, i)) for g in sorted(set(args.grids))]
    sweep(*files[2:], HEAT_FIELDS, groups, args.target, 1)


if __name__ == '__main__':
    main()
