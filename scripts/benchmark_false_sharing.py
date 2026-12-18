import argparse
import csv
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = 514
COLS = (66, 514)
STEPS = 200
LAYOUTS = ('aligned', 'split')
FIELDS = ('layout rows cols K N_requested N_actual repeat pitch block_cols '
          'alignment_bytes shared_lines_per_row time_s checksum max_error ok run status').split()


def measure(layout, rows, cols, k, n, repeat, run):
    cmd = [str(ROOT/'false_sharing'), layout, *map(str, (rows, cols, k, n, repeat))]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.stderr:
        print(p.stderr.strip(), flush=True)
    data = dict(item.split('=', 1) for item in p.stdout.split())
    expected = dict(layout=layout, rows=str(rows), cols=str(cols), K=str(k),
                    N_requested=str(n), N_actual=str(n), repeat=str(repeat),
                    pitch=str((cols+7)//8*8), block_cols=str((cols-2)//n),
                    alignment_bytes='0' if layout == 'aligned' else '32',
                    shared_lines_per_row='0' if layout == 'aligned' else str(n-1),
                    ok='1')
    valid = (p.returncode == 0 and all(data.get(key) == value for key, value in expected.items())
             and math.isfinite(float(data['time_s'])) and float(data['time_s']) > 0
             and math.isfinite(float(data['checksum'])) and 0 <= float(data['max_error']) <= 1e-10)
    data.update(run=run, status='ok' if valid else 'failed')
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    threads = [n for n in (1, 4, 8) if n <= len(cpus)]
    configs = [(n, layout) for n in threads for layout in LAYOUTS]
    if len(threads) < 2:
        parser.error('At least four allowed CPUs are required')
    line = subprocess.check_output(['getconf', 'LEVEL1_DCACHE_LINESIZE'], text=True).strip()
    if line != '64':
        parser.error(f'This experiment requires 64-byte L1 cache lines (reported {line})')
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ('warmup.csv', 'timings.csv')):
        parser.error('Output exists; choose a fresh directory')
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    print('Allowed CPUs:', cpus, flush=True)
    print('Cache line:', line, 'bytes', flush=True)
    for var in ('OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_WAIT_POLICY'):
        print(f'{var}={os.environ.get(var, "unset")}', flush=True)

    def record(writer, file, data, checksum):
        writer.writerow(data)
        file.flush()
        print(f"{data['rows']}x{data['cols']} N={data['N_requested']} {data['layout']} "
              f"run={data['run']} repeat={data['repeat']} time={data['time_s']} "
              f"shared={data['shared_lines_per_row']} status={data['status']}", flush=True)
        if data['status'] != 'ok' or (checksum is not None and checksum != data['checksum']):
            raise SystemExit('Incorrect run; raw data retained')

    with (args.out/'warmup.csv').open('x', newline='') as warm, \
         (args.out/'timings.csv').open('x', newline='') as timed:
        w = csv.DictWriter(warm, fieldnames=FIELDS)
        t = csv.DictWriter(timed, fieldnames=FIELDS)
        w.writeheader()
        t.writeheader()
        for cols in COLS:
            times, checksum = [], None
            for n, layout in configs:
                data = measure(layout, ROWS, cols, STEPS, n, 1, 0)
                record(w, warm, data, checksum)
                checksum = data['checksum']
                times.append(float(data['time_s']))
            repeat = max(1, min(math.ceil(0.2/min(times)), max(1, math.floor(10/max(times)))))
            print(f'{ROWS}x{cols} common repeat count: {repeat}', flush=True)
            for run in range(1, 4):
                order = configs if run%2 else list(reversed(configs))
                for n, layout in order:
                    record(t, timed, measure(layout, ROWS, cols, STEPS, n, repeat, run), checksum)


if __name__ == '__main__':
    main()
