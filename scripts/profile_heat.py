import argparse
import csv
import math
import os
import subprocess
import statistics
from pathlib import Path

from profile_usage import SWITCH_FIELDS, check_time, timed_command, read_switches

ROOT = Path(__file__).resolve().parents[1]
EVENTS = 'task-clock:u,context-switches:u,cycles:u,instructions:u,cache-misses:u,L1-dcache-load-misses:u'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--perf', default='perf')
    p.add_argument('--time', default='/usr/bin/time')
    p.add_argument('--events', default=EVENTS)
    p.add_argument('--log-dir', default='perf')
    p.add_argument('--experiment', choices=('loop', 'tile', 'persistent', 'scaling'), default='loop')
    p.add_argument('--grid', type=int)
    args = p.parse_args()
    try:
        check_time(args.time)
    except ValueError as e:
        p.error(str(e))
    if args.grid is None:
        args.grid = 32 if args.experiment == 'persistent' else 2048
    with (args.out/'timings.csv').open() as f:
        timings = list(csv.DictReader(f))
    h = len(os.sched_getaffinity(0))
    selected = [r for r in timings if int(r['N_requested']) == h]
    configs = [('row', 'NA'), ('column', 'NA')]
    if args.experiment == 'persistent':
        configs = [('row', 'NA'), ('persistent', 'NA')]
        selected = [r for r in selected if int(r['rows']) == args.grid and
                    (r['version'], r['tile']) in configs]
    if args.experiment == 'scaling':
        configs = [('persistent', 'NA')]
        selected = [r for r in selected if int(r['rows']) == args.grid and
                    (r['version'], r['tile']) in configs]
    if args.experiment == 'tile':
        selected = [r for r in selected if int(r['rows']) == args.grid]
        groups = {}
        for version, tile in [('row', 'NA')] + [('tiled', str(b)) for b in (16, 32, 64)]:
            runs = [r for r in selected if r['version'] == version and r['tile'] == tile]
            if sorted(int(r['run']) for r in runs) != [1, 2, 3] or any(
                    r['ok'] != '1' or r['status'] != 'ok' for r in runs):
                p.error('Need three successful runs for each tile and untiled row')
            groups[version, tile] = statistics.median(float(r['time_s']) for r in runs)
        best = min((key for key in groups if key[0] == 'tiled'), key=lambda key: groups[key])
        configs = [('row', 'NA'), best]
        print(f'G={args.grid}: fastest tile = {best[1]} (median {groups[best]:.9f} s)', flush=True)
        selected = [r for r in selected if (r['version'], r['tile']) in configs]
    if len(selected) != 3*len(configs) or any(r['ok'] != '1' or r['status'] != 'ok' or
            int(r['N_actual']) != h for r in selected):
        p.error('Need three successful timing runs for each selected configuration at H')
    for version, tile in configs:
        if sorted(int(r['run']) for r in selected if (r['version'], r['tile']) == (version, tile)) != [1, 2, 3]:
            p.error('Incomplete configuration')
    workloads = {(r['rows'], r['cols'], r['K_actual'], r['repeat'], r['checksum']) for r in selected}
    if len(workloads) != 1:
        p.error('Different workloads or checksums')
    R, C, K, repeat, checksum = workloads.pop()
    if args.experiment == 'scaling' and (
            int(R) != args.grid or int(C) != args.grid or int(K) != 100 or
            any(r['mode'] != 'fixed' or r['schedule'] != 'static' or r['chunk'] != 'NA'
                for r in selected)):
        p.error('Scaling profiles require a square grid, K=100 and static block scheduling')
    updates = (int(R)-2)*(int(C)-2)*int(K)*int(repeat)
    events = args.events.split(',')
    log = args.out/args.log_dir
    log.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, LC_ALL='C', OMP_DYNAMIC='FALSE')
    fields = ['version', 'N', 'repeat', 'run', 'time_s', 'checksum', 'updates', 'status',
              *events, *SWITCH_FIELDS, 'context_switches_per_simulation', 'L1_event_label', 'IPC', 'cache_misses_per_update', 'L1_misses_per_update']
    if args.experiment in ('tile', 'persistent', 'scaling'):
        fields[1:1] = ['rows', 'cols', 'tile']
    failed = False
    with (log/'counters.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in range(1, 4):
            for version, tile in configs:
                stem = f'{version if tile == "NA" else version + "_" + tile}_{run}'
                usage_log = log/f'{stem}.time.txt'
                heat_cmd = [str(ROOT/'heat'), '--version', version, '--rows', R, '--cols', C,
                            '--steps', K, '--threads', str(h), '--repeat', repeat, '--profile']
                if tile != 'NA':
                    heat_cmd += ['--tile', tile]
                cmd = [args.perf, 'stat', '-x', ';', '-e', args.events, '--',
                       *timed_command(args.time, usage_log, heat_cmd)]
                row = dict.fromkeys(fields, 'NA')
                if args.experiment in ('tile', 'persistent', 'scaling'):
                    row.update(rows=R, cols=C, tile=tile)
                row.update(version=version, N=h, repeat=repeat, run=run, updates=updates, status='error')
                stdout = stderr = ''
                try:
                    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
                    stdout, stderr = result.stdout, result.stderr
                    for line in stderr.splitlines():
                        parts = line.split(';')
                        if len(parts) < 3:
                            continue
                        label = parts[2]
                        event = label
                        # Some perf versions omit the modifier from this event label.
                        if label == 'L1-dcache-load-misses' and label not in events and label + ':u' in events:
                            event = label + ':u'
                        if event in events:
                            try:
                                value = float(parts[0])
                                if math.isfinite(value) and value >= 0:
                                    row[event] = value
                                    if event in ('L1-dcache-load-misses:u', 'L1-dcache-load-misses'):
                                        row['L1_event_label'] = label
                            except ValueError:
                                pass
                    try:
                        out = dict(v.split('=', 1) for v in stdout.split())
                        row.update(time_s=out['time_s'], checksum=out['checksum'])
                        if (result.returncode == 0 and out['ok'] == '1' and
                                int(out['N_actual']) == h and int(out['K_actual']) == int(K) and
                                int(out['repeat']) == int(repeat) and out['max_error'] == 'NA' and
                                out['version'] == version and out.get('tile', 'NA') == tile and
                                float(out['checksum']) == float(checksum) and
                                math.isfinite(float(out['time_s'])) and float(out['time_s']) > 0):
                            row.update(read_switches(usage_log))
                            if row['context_switches_total'] != 'NA':
                                row['context_switches_per_simulation'] = row['context_switches_total']/int(repeat)
                            row['status'] = 'ok' if all(row[e] != 'NA' for e in (*events, *SWITCH_FIELDS)) else 'partial'
                    except (KeyError, ValueError):
                        pass
                except subprocess.TimeoutExpired as e:
                    row['status'] = 'timeout'
                    stdout = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
                    stderr = (e.stderr or b'').decode(errors='replace') if isinstance(e.stderr, bytes) else (e.stderr or '')
                except OSError as e:
                    stderr = str(e)
                (log/f'{stem}.txt').write_text(
                    ' '.join(cmd)+'\n'+ '\n'.join(f'{k}={env.get(k, "unset")}' for k in
                    ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY')) +
                    '\n\n'+stdout+'\n'+stderr)
                if row['status'] in ('ok', 'partial'):
                    cycles, instructions = row.get('cycles:u', 'NA'), row.get('instructions:u', 'NA')
                    if cycles != 'NA' and cycles > 0 and instructions != 'NA':
                        row['IPC'] = instructions/cycles
                    for event, name in [('cache-misses:u', 'cache_misses_per_update'),
                                        ('L1-dcache-load-misses:u', 'L1_misses_per_update')]:
                        if row.get(event, 'NA') != 'NA':
                            row[name] = row[event]/updates
                else:
                    failed = True
                writer.writerow(row)
                f.flush()
                print(f"{version} tile={tile} N={h} run={run}: {row['status']}", flush=True)
    if failed:
        raise SystemExit('Profiling failed for one or more runs; inspect raw logs')


if __name__ == '__main__':
    main()
