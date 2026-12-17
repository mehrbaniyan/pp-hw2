import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

from benchmark import ROOT, FIELDS, measure

CONVERGENCE_FIELDS = ('version,G,tol,N_actual,run,K_actual,final_residual,converged,max_error,ok').split(',')


def measure_convergence(version, n, g, tol, repeat, run):
    row = dict.fromkeys(FIELDS, 'NA')
    row.update(version=version, rows=g, cols=g, K_requested=2000,
               N_requested=n, schedule='NA' if version == 'serial' else 'static',
               mode='convergence', tol=tol, repeat=repeat, run=run, ok=0, status='error')
    conv = dict.fromkeys(CONVERGENCE_FIELDS, 'NA')
    conv.update(version=version, G=g, tol=tol, run=run, ok=0)
    cmd = [str(ROOT/'heat'), '--version', version, '--rows', str(g), '--cols', str(g),
           '--steps', '2000', '--threads', str(n), '--tol', str(tol), '--repeat', str(repeat)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        row['status'] = 'timeout'
        print('Timeout:', ' '.join(cmd), flush=True)
        return row, conv
    if p.stderr:
        print(p.stderr.strip(), flush=True)
    try:
        fields = dict(v.split('=', 1) for v in p.stdout.split())
        for key in ('K_actual', 'N_actual', 'time_s', 'checksum', 'max_error'):
            row[key] = fields[key]
        for key in ('K_actual', 'N_actual', 'max_error', 'final_residual', 'converged'):
            conv[key] = fields[key]
        k = int(fields['K_actual'])
        residual = float(fields['final_residual'])
        converged = int(fields['converged'])
        valid = (p.returncode == 0 and fields['ok'] == '1' and
                 fields['version'] == version and int(fields['rows']) == g and int(fields['cols']) == g and
                 1 <= k <= 2000 and int(fields['N_actual']) == n and
                 int(fields['N_requested']) == n and int(fields['repeat']) == repeat and
                 fields['schedule'] == row['schedule'] and fields['chunk'] == 'NA' and
                 math.isfinite(float(fields['time_s'])) and float(fields['time_s']) > 0 and
                 math.isfinite(float(fields['checksum'])) and
                 0 <= float(fields['max_error']) <= 1e-10 and
                 math.isfinite(residual) and residual >= 0 and
                 converged == int(residual <= tol) and (converged or k == 2000))
        row.update(ok=int(valid), status='ok' if valid else 'failed')
        conv['ok'] = int(valid)
    except (ValueError, KeyError):
        print('Invalid output:', p.stdout, flush=True)
    return row, conv


def signature(row, conv):
    return int(row['K_actual']), float(row['checksum']), float(conv['final_residual']), int(conv['converged'])


def record(row, conv, writer, conv_writer):
    writer.writerow(row)
    conv_writer.writerow(conv)
    print(f"{row['version']} G={row['rows']} tol={row['tol']} N={row['N_requested']} "
          f"run={row['run']} K={row['K_actual']} residual={conv['final_residual']} "
          f"converged={conv['converged']} repeat={row['repeat']} time={row['time_s']} "
          f"status={row['status']}", flush=True)


def check_match(row, conv, baseline):
    if row['ok'] == 1 and signature(row, conv) != baseline:
        row.update(ok=0, status='failed')
        conv['ok'] = 0


def fixed_control(version, n, g, baseline, repeat, run, writer):
    row = measure(version, n, g, baseline[0], repeat, run)
    if row['ok'] == 1 and float(row['checksum']) != baseline[1]:
        row.update(ok=0, status='failed')
    writer.writerow(row)
    print(f"fixed control {version} G={g} N={n} run={run} K={row['K_actual']} "
          f"repeat={repeat} time={row['time_s']} status={row['status']}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        parser.error('At least two available CPUs are required')
    h = len(cpus)
    ns = sorted({2, h})
    configs = [('serial', 1)] + [(v, n) for n in ns for v in ('critical', 'reduction')]
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    print('Allowed CPUs:', cpus, flush=True)
    for key in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{key}={os.environ.get(key, "unset")}', flush=True)

    files = [('warmup.csv', FIELDS), ('convergence_warmup.csv', CONVERGENCE_FIELDS),
             ('timings.csv', FIELDS), ('convergence.csv', CONVERGENCE_FIELDS),
             ('fixed_warmup.csv', FIELDS), ('fixed_timings.csv', FIELDS)]
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name, _ in files):
        parser.error('Output exists; choose a fresh directory to preserve the measurements')
    from contextlib import ExitStack
    failed = False
    with ExitStack() as stack:
        handles = [stack.enter_context((args.out/name).open('x', newline='')) for name, _ in files]
        writers = [csv.DictWriter(f, fieldnames=fields) for f, (_, fields) in zip(handles, files)]
        for writer in writers:
            writer.writeheader()
        warm, cwarm, measured, cmeasured, fwarm, fmeasured = writers
        for g in (64, 256):
            for tol in (0.1, 0.01):
                baseline = None
                times = []
                for version, n in configs:
                    row, conv = measure_convergence(version, n, g, tol, 1, 0)
                    if baseline is None and row['ok'] == 1:
                        baseline = signature(row, conv)
                    if baseline is not None:
                        check_match(row, conv, baseline)
                    record(row, conv, warm, cwarm)
                    for f in handles:
                        f.flush()
                    if row['ok'] != 1:
                        raise SystemExit('Warm-up failed; check the saved rows')
                    times.append(float(row['time_s']))
                # Match fixed-step work to the stopping step of the G=256, tol=0.1 case.
                control = g == 256 and tol == 0.1
                fixed_configs = [('serial', 1), ('persistent', h)] if control else []
                for version, n in fixed_configs:
                    row = fixed_control(version, n, g, baseline, 1, 0, fwarm)
                    handles[4].flush()
                    if row['ok'] != 1:
                        raise SystemExit('Fixed-step warm-up failed')
                    times.append(float(row['time_s']))
                repeat = max(1, math.ceil(.25/min(times)))
                limit = max(1, math.floor(10/max(times)))
                if repeat > limit:
                    repeat = limit
                    print('Repeat count capped by the slowest warm-up', flush=True)
                print(f'G={g} tol={tol} common repeat count: {repeat}', flush=True)
                for run in range(1, 4):
                    for version, n in configs:
                        row, conv = measure_convergence(version, n, g, tol, repeat, run)
                        check_match(row, conv, baseline)
                        record(row, conv, measured, cmeasured)
                        failed |= row['ok'] != 1
                        for f in handles:
                            f.flush()
                    for version, n in fixed_configs:
                        row = fixed_control(version, n, g, baseline, repeat, run, fmeasured)
                        handles[5].flush()
                        failed |= row['ok'] != 1
    if failed:
        raise SystemExit('One or more measured runs failed; raw rows retained')


if __name__ == '__main__':
    main()
