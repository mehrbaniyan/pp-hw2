import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = 'version,G,N_requested,N_actual,repeat,run,time_s,avg,max_temp,total_change,ok,status'.split(',')
STATS = ('avg', 'max_temp', 'total_change')
GRIDS = (256, 1024, 2048)


def configurations(h, fused=False):
    ns = sorted({n for n in (1, 2, 3, 4, 8, h) if n <= h})
    versions = ('data', 'fused') if fused else ('data', 'sections')
    return [('serial', 1)] + [(v, n) for n in ns for v in versions]


def command(version, g, n, repeat):
    return [str(ROOT/'heat'), '--diagnostic', '--version', version,
            '--rows', str(g), '--cols', str(g), '--threads', str(n),
            '--repeat', str(repeat)]


def close_stats(row, reference):
    return all(math.isfinite(float(row[k])) and math.isfinite(float(reference[k])) and
               abs(float(row[k])-float(reference[k])) <= 1e-10*max(1.0, abs(float(reference[k])))
               for k in STATS)


def parse_output(line, version, g, n, repeat):
    fields = dict(item.split('=', 1) for item in line.split())
    if (fields['version'] != version or int(fields['rows']) != g or int(fields['cols']) != g or
            int(fields['N_requested']) != n or int(fields['N_actual']) != n or
            int(fields['repeat']) != repeat):
        raise ValueError('Unexpected workload or thread count')
    if not math.isfinite(float(fields['time_s'])) or float(fields['time_s']) <= 0:
        raise ValueError('Invalid time')
    return fields


def measure(version, g, n, repeat, run, reference=None):
    row = dict.fromkeys(FIELDS, 'NA')
    row.update(version=version, G=g, N_requested=n, repeat=repeat, run=run,
               ok=0, status='error')
    cmd = command(version, g, n, repeat)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        row['status'] = 'timeout'
        print('Timeout:', ' '.join(cmd), flush=True)
        return row
    if p.stderr:
        print(p.stderr.strip(), flush=True)
    try:
        out = parse_output(p.stdout, version, g, n, repeat)
        row.update({name: out[name] for name in ('N_actual', 'time_s', *STATS)})
        valid = p.returncode == 0 and out['ok'] == '1' and close_stats(row, reference or row)
        row.update(ok=int(valid), status='ok' if valid else 'failed')
    except (ValueError, KeyError):
        print('Invalid output:', p.stdout, flush=True)
    return row


def record(writer, file, row):
    writer.writerow(row)
    file.flush()
    print(f"{row['version']} G={row['G']} N={row['N_requested']} "
          f"run={row['run']} repeat={row['repeat']} time={row['time_s']} "
          f"avg={row['avg']} max={row['max_temp']} change={row['total_change']} "
          f"status={row['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fused', action='store_true', help='Compare data and fused diagnostics separately')
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    h = len(cpus)
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    configs = configurations(h, args.fused)
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ('warmup.csv', 'functional.csv')):
        parser.error('Output exists; choose a different OUT directory')
    print('Allowed CPUs:', cpus, flush=True)
    for k in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{k}={os.environ.get(k, "unset")}', flush=True)
    failed = False
    with (args.out/'warmup.csv').open('x', newline='') as w, \
         (args.out/'functional.csv').open('x', newline='') as f:
        warmups = csv.DictWriter(w, fieldnames=FIELDS)
        trials = csv.DictWriter(f, fieldnames=FIELDS)
        warmups.writeheader()
        trials.writeheader()
        for g in GRIDS:
            times = []
            reference = None
            for v, n in configs:
                row = measure(v, g, n, 1, 0, reference)
                record(warmups, w, row)
                if row['ok'] != 1:
                    raise SystemExit('Warm-up failed; see saved CSV')
                if v == 'serial':
                    reference = row
                times.append(float(row['time_s']))
            repeat = max(1, math.ceil(.2/min(times)))
            # Keep long or highly variable versions below the process timeout.
            limit = max(1, math.floor(10/max(times)))
            if repeat > limit:
                repeat = limit
                print(f'G={g}: repeat capped by slowest warm-up', flush=True)
            print(f'G={g} common repeat count: {repeat}', flush=True)
            for run in range(1, 4):
                order = list(reversed(configs)) if args.fused and run == 2 else configs
                for v, n in order:
                    row = measure(v, g, n, repeat, run, reference)
                    record(trials, f, row)
                    failed |= row['ok'] != 1
    if failed:
        raise SystemExit('One or more measured runs failed; raw rows were retained')


if __name__ == '__main__':
    main()
