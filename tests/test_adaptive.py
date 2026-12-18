import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / 'heat'
THRESHOLD = json.loads((ROOT/'adaptive-rule.json').read_text())['threshold']
ENV = dict(os.environ, OMP_DYNAMIC='FALSE')


def check(r, c, k, n):
    cmd = [str(HEAT), '--version', 'adaptive', '--rows', str(r),
           '--cols', str(c), '--steps', str(k), '--threads', str(n)]
    p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=30)
    fields = dict(item.split('=', 1) for item in p.stdout.split())
    selected = 'serial' if THRESHOLD == 0 or r*c < THRESHOLD*THRESHOLD or n == 1 or k == 0 else 'persistent'
    actual = 1 if selected == 'serial' else n
    assert p.returncode == 0 and fields['ok'] == '1', (cmd, p.stdout, p.stderr)
    assert fields['version'] == 'adaptive'
    assert fields['selected'] == selected and int(fields['threshold']) == THRESHOLD
    assert int(fields['rows']) == r and int(fields['cols']) == c
    assert int(fields['K_actual']) == k
    assert int(fields['N_requested']) == n and int(fields['N_actual']) == actual
    assert fields['schedule'] == ('NA' if selected == 'serial' else 'static')
    assert fields['chunk'] == 'NA'
    assert math.isfinite(float(fields['checksum']))
    assert 0 <= float(fields['max_error']) <= 1e-10
    print(f"PASS adaptive {r}x{c} K={k} N={n} selected={selected} "
          f"N_actual={actual} max_error={fields['max_error']}")


def main():
    count = 0
    for r, c in [(5, 7), (35, 37), (255, 255), (256, 256), (257, 257),
                 (127, 513), (128, 512)]:
        for k in (1, 2, 7):
            for n in (1, 2, 4):
                check(r, c, k, n)
                count += 1
    if THRESHOLD not in (0, 256):
        for g in (THRESHOLD-1, THRESHOLD, THRESHOLD+1):
            check(g, g, 7, 4)
            count += 1
    # Exercise the actual H=8 path when eight CPUs are available.
    if len(os.sched_getaffinity(0)) >= 8:
        for g in (255, 256, 257):
            check(g, g, 7, 8)
            count += 1
    check(256, 256, 0, 4)
    count += 1
    print(f'All {count} adaptive grid tests passed.')
    invalid = [
        ['--tol', '.01'], ['--schedule', 'dynamic,1'], ['--tile', '16'],
        ['--threads', '0'],
    ]
    base = [str(HEAT), '--version', 'adaptive', '--rows', '5', '--cols', '7',
            '--steps', '7', '--threads', '4']
    for args in invalid:
        p = subprocess.run(base + args, env=ENV, capture_output=True, text=True, timeout=30)
        assert p.returncode == 2, (args, p.stdout, p.stderr)
        print('PASS invalid adaptive', ' '.join(args))
    print(f'All {len(invalid)} adaptive invalid-input tests passed.')


if __name__ == '__main__':
    main()
