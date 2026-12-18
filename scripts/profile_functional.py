import argparse
import csv
import hashlib
import math
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

from benchmark_functional import ROOT, STATS, command, close_stats, parse_output

from profile_usage import SWITCH_FIELDS, check_time, timed_command, read_switches

EVENTS = 'task-clock:u,context-switches:u,cycles:u,instructions:u,cache-misses:u,L1-dcache-load-misses:u'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fused', action='store_true', help='Profile the separate data/fused comparison')
    parser.add_argument('--perf', default='perf')
    parser.add_argument('--time', default='/usr/bin/time')
    parser.add_argument('--events', default=EVENTS)
    parser.add_argument('--log-dir', default='perf')
    args = parser.parse_args()
    try:
        check_time(args.time)
    except ValueError as e:
        parser.error(str(e))
    with (args.out/'functional.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['G'] == '2048']
    h = len(os.sched_getaffinity(0))
    if args.fused:
        configs = [(v, n) for n in sorted({min(3, h), h}) for v in ('data', 'fused')]
    else:
        configs = [('serial', 1)] + [(v, n) for n in sorted({min(3, h), h})
                                     for v in ('data', 'sections')]
    ref = next(r for r in rows if r['version'] == 'serial' and r['run'] == '1')
    medians = []
    for v, n in configs:
        group = [r for r in rows if r['version'] == v and int(r['N_requested']) == n]
        if sorted(int(r['run']) for r in group) != [1, 2, 3] or any(
                r['status'] != 'ok' or r['ok'] != '1' or
                int(r['N_actual']) != n or not close_stats(r, ref) for r in group):
            parser.error('Need three successful diagnostic trials per profile configuration')
        medians.append(statistics.median(float(r['time_s']) for r in group))
    # Dilute process startup and input loading in whole-process perf counts.
    repeats = max(1, min(math.ceil(.75/min(medians)), math.floor(15/max(medians))))
    print(f'G=2048: profile repeat count {repeats}', flush=True)
    env = dict(os.environ, LC_ALL='C', OMP_DYNAMIC='FALSE')
    events = args.events.split(',')
    log = args.out/args.log_dir
    log.mkdir(parents=True, exist_ok=False)
    fields = ['version','G','N_requested','N_actual','repeat','run','time_s', *STATS,
              'input_sha256','status',*events,*SWITCH_FIELDS,'context_switches_per_operation','IPC','cache_misses_per_operation','L1_misses_per_operation']
    failed = False
    with tempfile.TemporaryDirectory(prefix='heat_diagnostics_') as tmp:
        path = Path(tmp)/'grids.bin'
        prepare = [str(ROOT/'heat'), '--diagnostic', '--rows', '2048', '--cols', '2048',
                   '--prepare', str(path)]
        made = subprocess.run(prepare, capture_output=True, text=True, env=env, timeout=60)
        (log/'prepare.txt').write_text(' '.join(prepare)+'\n'+made.stdout+made.stderr)
        if made.returncode:
            raise SystemExit('Preparing profile inputs failed')
        prepared = dict(item.split('=', 1) for item in made.stdout.split())
        if prepared['ok'] != '1' or not close_stats(prepared, ref):
            raise SystemExit('Prepared statistics do not match benchmark')
        digest = hashlib.sha256()
        with path.open('rb') as binary:
            for block in iter(lambda: binary.read(1 << 20), b''):
                digest.update(block)
        sha = digest.hexdigest()
        with (log/'counters.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for run in range(1, 4):
                for v, n in configs:
                    stem = f'{v}_N{n}_{run}'
                    usage_log = log/f'{stem}.time.txt'
                    heat_cmd = [*command(v, 2048, n, repeats), '--profile', '--input', str(path)]
                    cmd = [args.perf, 'stat', '-x', ';', '-e', args.events, '--',
                           *timed_command(args.time, usage_log, heat_cmd)]
                    row = dict.fromkeys(fields, 'NA')
                    row.update(version=v, G=2048, N_requested=n, repeat=repeats, run=run,
                               input_sha256=sha, status='error')
                    stdout = stderr = ''
                    try:
                        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
                        stdout, stderr = p.stdout, p.stderr
                        for line in stderr.splitlines():
                            parts = line.split(';')
                            if len(parts) < 3:
                                continue
                            label = parts[2].strip()
                            event = label if label in events else label+':u'
                            if event in events:
                                try:
                                    val = float(parts[0])
                                    if math.isfinite(val) and val >= 0:
                                        row[event] = val
                                except ValueError:
                                    pass
                        out = parse_output(stdout, v, 2048, n, repeats)
                        row.update({k:out[k] for k in ('N_actual','time_s',*STATS)})
                        if p.returncode == 0 and out['ok'] == '1' and close_stats(out, ref):
                            row.update(read_switches(usage_log))
                            if row['context_switches_total'] != 'NA':
                                row['context_switches_per_operation'] = row['context_switches_total']/repeats
                            row['status'] = 'ok' if all(row[e] != 'NA' for e in (*events, *SWITCH_FIELDS)) else 'partial'
                    except subprocess.TimeoutExpired as e:
                        row['status'] = 'timeout'
                        stdout = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
                        stderr = (e.stderr or b'').decode(errors='replace') if isinstance(e.stderr, bytes) else (e.stderr or '')
                    except (KeyError, ValueError, OSError) as e:
                        stderr += '\n'+str(e)
                    (log/f'{stem}.txt').write_text(
                        ' '.join(cmd)+'\n'+ '\n'.join(f'{k}={env.get(k,"unset")}' for k in
                        ('OMP_DYNAMIC','OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY'))+
                        '\n\n'+stdout+'\n'+stderr)
                    if row['status'] in ('ok', 'partial'):
                        cycles, instructions = row.get('cycles:u','NA'), row.get('instructions:u','NA')
                        if cycles != 'NA' and cycles > 0 and instructions != 'NA':
                            row['IPC'] = instructions/cycles
                        for event, name in [('cache-misses:u','cache_misses_per_operation'),
                                            ('L1-dcache-load-misses:u','L1_misses_per_operation')]:
                            if row.get(event,'NA') != 'NA':
                                row[name] = row[event]/repeats
                    else:
                        failed = True
                    writer.writerow(row)
                    f.flush()
                    print(f'{v} N={n} run={run}: {row["status"]}', flush=True)
    if failed:
        raise SystemExit('One or more profiles failed; see saved logs')


if __name__ == '__main__':
    main()
