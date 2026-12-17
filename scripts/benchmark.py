import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('version,rows,cols,K_requested,K_actual,N_requested,N_actual,'
          'schedule,chunk,tile,mode,tol,repeat,run,time_s,checksum,max_error,ok,status').split(',')


SCHEDULES = ("static", "static,1", "dynamic,1", "dynamic,16", "guided,1")


def measure(version, n, g, k, repeat, run, schedule=None):
    row = dict.fromkeys(FIELDS, 'NA')
    row.update(version=version, rows=g, cols=g, K_requested=k,
               N_requested=n, schedule='NA' if version == 'serial' else 'static',
               mode='fixed', repeat=repeat, run=run, ok=0, status='error')
    cmd = [str(ROOT/'heat'), '--version', version, '--rows', str(g), '--cols', str(g),
           '--steps', str(k), '--threads', str(n), '--repeat', str(repeat)]
    if schedule is not None:
        name, _, chunk = schedule.partition(',')
        row.update(schedule=name, chunk=chunk or 'NA')
        cmd += ['--schedule', schedule]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        row['status'] = 'timeout'
        print('Timeout:', ' '.join(cmd), flush=True)
        return row
    if p.stderr:
        print(p.stderr.strip(), flush=True)
    try:
        fields = dict(item.split('=', 1) for item in p.stdout.split())
        for key in ('K_actual', 'N_actual', 'time_s', 'checksum', 'max_error'):
            row[key] = fields[key]
        valid = (p.returncode == 0 and fields['ok'] == '1' and
                 int(fields['K_actual']) == k and int(fields['N_actual']) == n and
                 int(fields['repeat']) == repeat and fields['schedule'] == row['schedule'] and
                 fields['chunk'] == row['chunk'] and float(fields['time_s']) > 0 and
                 math.isfinite(float(fields['time_s'])) and
                 math.isfinite(float(fields['checksum'])) and
                 0 <= float(fields['max_error']) <= 1e-10)
        row.update(ok=int(valid), status='ok' if valid else 'failed')
    except (ValueError, KeyError):
        print('Invalid output:', p.stdout, flush=True)
    return row


def record(writer, f, row):
    writer.writerow(row)
    f.flush()
    print(f"{row['version']} N={row['N_requested']} run={row['run']} "
          f"schedule={row['schedule']} chunk={row['chunk']} "
          f"repeat={row['repeat']} time={row['time_s']} status={row['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--experiment', choices=('basic', 'loop', 'schedule'), default='basic')
    parser.add_argument('--threads', type=int, nargs='+')
    parser.add_argument('--out', type=Path, default=ROOT/'results/basic')
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if args.threads is None:
        args.threads = ([len(cpus)] if args.experiment == 'schedule' else
                        [2, len(cpus)] if args.experiment == 'loop' else
                        [n for n in sorted({1, 2, 4, 8, len(cpus)}) if n <= len(cpus)])
    if args.grid < 3 or args.steps < 1 or min(args.threads) < 1:
        parser.error('Invalid workload or thread count')
    if max(args.threads) > len(cpus):
        parser.error('Requested threads exceed available CPUs')
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    ns = sorted(set(args.threads))
    if args.experiment == 'loop':
        configs = [(v, n, None) for n in ns for v in ('row', 'column')]
    elif args.experiment == 'schedule':
        configs = [('row', n, schedule) for n in ns for schedule in SCHEDULES]
    else:
        configs = [('serial', 1, None)] + [('row', n, None) for n in ns]
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ('warmup.csv', 'timings.csv')):
        parser.error('Output exists; choose another directory to preserve the measurements')
    print('Allowed CPUs:', cpus, flush=True)
    for key in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{key}={os.environ.get(key, "unset")}', flush=True)
    times = []
    with (args.out/'warmup.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for version, n, schedule in configs:
            row = measure(version, n, args.grid, args.steps, 1, 0, schedule)
            record(writer, f, row)
            if row['ok'] != 1:
                raise SystemExit('Warm-up failed; see the saved CSV and terminal output')
            times.append(float(row['time_s']))
    repeat = max(1, math.ceil(0.15/min(times)))
    print(f'Common repeat count: {repeat} (estimated from the fastest warm-up)', flush=True)
    failed = False
    with (args.out/'timings.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for run in range(1, 4):
            for version, n, schedule in configs:
                row = measure(version, n, args.grid, args.steps, repeat, run, schedule)
                record(writer, f, row)
                failed |= row['ok'] != 1
    if failed:
        raise SystemExit('One or more measured runs failed; raw rows retained')


if __name__ == '__main__':
    main()
