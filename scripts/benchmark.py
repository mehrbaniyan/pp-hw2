import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('version,rows,cols,K_requested,K_actual,N_requested,N_actual,'
          'schedule,chunk,tile,mode,tol,repeat,run,time_s,checksum,max_error,ok,status').split(',')


TILES = (16, 32, 64)

SCHEDULES = ("static", "static,1", "dynamic,1", "dynamic,16", "guided,1")


def measure(version, n, g, k, repeat, run, schedule=None, tile=None, adaptive_grid=None):
    row = dict.fromkeys(FIELDS, 'NA')
    row.update(version=version, rows=g, cols=g, K_requested=k,
               N_requested=n, schedule='NA' if version == 'serial' else 'static',
               mode='fixed', repeat=repeat, run=run, ok=0, status='error')
    expected_n = n
    if version == 'adaptive':
        selected = 'serial' if adaptive_grid == 0 or g < adaptive_grid or n == 1 else 'persistent'
        expected_n = 1 if selected == 'serial' else n
        row.update(selected='NA', threshold='NA',
                   schedule='NA' if selected == 'serial' else 'static')
    cmd = [str(ROOT/'heat'), '--version', version, '--rows', str(g), '--cols', str(g),
           '--steps', str(k), '--threads', str(n), '--repeat', str(repeat)]
    if schedule is not None:
        name, _, chunk = schedule.partition(',')
        row.update(schedule=name, chunk=chunk or 'NA')
        cmd += ['--schedule', schedule]
    if tile is not None:
        row['tile'] = str(tile)
        cmd += ['--tile', str(tile)]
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
                 int(fields['K_actual']) == k and int(fields['N_actual']) == expected_n and
                 int(fields['repeat']) == repeat and fields['schedule'] == row['schedule'] and
                 fields['chunk'] == row['chunk'] and fields.get('tile', 'NA') == row['tile'] and float(fields['time_s']) > 0 and
                 math.isfinite(float(fields['time_s'])) and
                 math.isfinite(float(fields['checksum'])) and
                 0 <= float(fields['max_error']) <= 1e-10)
        if version == 'adaptive':
            row.update(selected=fields['selected'], threshold=fields['threshold'])
            valid = (valid and fields['selected'] == selected and
                     int(fields['threshold']) == adaptive_grid and
                     fields['version'] == version and int(fields['rows']) == g and
                     int(fields['cols']) == g and int(fields['N_requested']) == n)
        row.update(ok=int(valid), status='ok' if valid else 'failed')
    except (ValueError, KeyError):
        print('Invalid output:', p.stdout, flush=True)
    return row


def record(writer, f, row):
    writer.writerow(row)
    f.flush()
    selection = f" selected={row['selected']} actual={row['N_actual']}" if row['version'] == 'adaptive' else ''
    print(f"{row['version']} N={row['N_requested']} run={row['run']} "
          f"G={row['rows']} schedule={row['schedule']} chunk={row['chunk']} tile={row['tile']} "
          f"repeat={row['repeat']} time={row['time_s']} status={row['status']}{selection}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--experiment', choices=('basic', 'loop', 'schedule', 'tile', 'persistent', 'barrier', 'scaling', 'break_even', 'adaptive'), default='basic')
    parser.add_argument('--threads', type=int, nargs='+')
    parser.add_argument('--out', type=Path, default=ROOT/'results/basic')
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 500 if args.experiment in ('persistent', 'barrier') else 100
    cpus = sorted(os.sched_getaffinity(0))
    if args.threads is None:
        args.threads = ([len(cpus)] if args.experiment in ('schedule', 'tile', 'barrier', 'break_even', 'adaptive') else
                        [2, len(cpus)] if args.experiment == 'loop' else
                        [1, min(2, len(cpus)), len(cpus)] if args.experiment == 'persistent' else
                        [n for n in sorted({1, 2, 4, 8, len(cpus)}) if n <= len(cpus)])
    grids = [args.grid] if args.grid is not None else ([1024, 2048] if args.experiment == 'tile' else
             [32, 128, 1024] if args.experiment == 'persistent' else
             [32, 1024] if args.experiment == 'barrier' else
             [256, 512, 1024, 2048] if args.experiment == 'scaling' else
             [16, 32, 64, 128, 256, 512, 1024] if args.experiment == 'break_even' else
             [48, 192, 768] if args.experiment == 'adaptive' else [1024])
    if min(grids) < 3 or args.steps < 1 or min(args.threads) < 1:
        parser.error('Invalid workload or thread count')
    if max(args.threads) > len(cpus):
        parser.error('Requested threads exceed available CPUs')
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    ns = sorted(set(args.threads))
    adaptive_grid = None
    if args.experiment == 'loop':
        configs = [(v, n, None, None) for n in ns for v in ('row', 'column')]
    elif args.experiment == 'schedule':
        configs = [('row', n, schedule, None) for n in ns for schedule in SCHEDULES]
    elif args.experiment == 'persistent':
        configs = [(v, n, None, None) for n in ns for v in ('row', 'persistent')]
    elif args.experiment == 'scaling':
        configs = [('serial', 1, None, None)] + [
            (v, n, None, None) for n in ns for v in ('row', 'persistent')]
    elif args.experiment == 'break_even':
        if ns != [len(cpus)] or args.steps != 100:
            parser.error('Break-even sweep requires N=H and K=100')
        configs = [('serial', 1, None, None), ('persistent', ns[0], None, None)]
    elif args.experiment == 'adaptive':
        if ns != [len(cpus)] or args.steps != 100 or grids != [48, 192, 768] or ns[0] < 2:
            parser.error('Adaptive sweep requires G=48,192,768, N=H (at least 2) and K=100')
        rule_text = (ROOT/'adaptive-rule.json').read_text(encoding='utf-8')
        rule = json.loads(rule_text)
        adaptive_grid = rule['threshold']
        if type(adaptive_grid) is not int or adaptive_grid not in (0, 16, 32, 64, 128, 256, 512, 1024):
            parser.error('Invalid frozen adaptive threshold')
        if rule['H'] != ns[0]:
            print('Warning: frozen rule was trained at a different H; recalibrate before using it as a new hardware policy', flush=True)
        print(f"Frozen adaptive threshold: {adaptive_grid} (training H={rule['H']})", flush=True)
        configs = [('serial', 1, None, None), ('persistent', ns[0], None, None),
                   ('adaptive', ns[0], None, None)]
    elif args.experiment == 'barrier':
        configs = [(v, n, None, None) for n in ns for v in ('persistent', 'persistent_explicit')]
    elif args.experiment == 'tile':
        configs = [(v, n, None, b) for n in ns for v, b in [('row', None)] + [('tiled', b) for b in TILES]]
    else:
        configs = [('serial', 1, None, None)] + [('row', n, None, None) for n in ns]
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ('warmup.csv', 'timings.csv')):
        parser.error('Output exists; choose another directory to preserve the measurements')
    if args.experiment == 'adaptive':
        with (args.out/'adaptive-rule.json').open('x', encoding='utf-8') as f:
            f.write(rule_text)
    print('Allowed CPUs:', cpus, flush=True)
    for key in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{key}={os.environ.get(key, "unset")}', flush=True)
    failed = False
    with (args.out/'warmup.csv').open('x', newline='') as f, \
         (args.out/'timings.csv').open('x', newline='') as measured:
        fields = FIELDS + ['selected', 'threshold'] if args.experiment == 'adaptive' else FIELDS
        writer = csv.DictWriter(f, fieldnames=fields, restval='NA')
        writer.writeheader()
        measured_writer = csv.DictWriter(measured, fieldnames=fields, restval='NA')
        measured_writer.writeheader()
        for g in grids:
            times = []
            for version, n, schedule, tile in configs:
                row = measure(version, n, g, args.steps, 1, 0, schedule, tile, adaptive_grid)
                record(writer, f, row)
                if row['ok'] != 1:
                    raise SystemExit('Warm-up failed; see the saved CSV and terminal output')
                times.append(float(row['time_s']))
            repeat = max(1, math.ceil(0.15/min(times)))
            if args.experiment in ('persistent', 'barrier', 'scaling', 'break_even', 'adaptive'):
                # Avoid excessive repeat counts when warm-up times vary widely.
                limit = max(1, math.floor(10/max(times)))
                if repeat > limit:
                    repeat = limit
                    print(f'G={g}: repeat count capped by the slowest warm-up', flush=True)
            print(f'G={g} common repeat count: {repeat} (estimated from warm-ups)', flush=True)
            for run in range(1, 4):
                for version, n, schedule, tile in configs:
                    row = measure(version, n, g, args.steps, repeat, run, schedule, tile, adaptive_grid)
                    record(measured_writer, measured, row)
                    failed |= row['ok'] != 1
    if failed:
        raise SystemExit('One or more measured runs failed; raw rows retained')


if __name__ == '__main__':
    main()
