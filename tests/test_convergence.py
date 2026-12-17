import csv
import math
import subprocess
import tempfile
from pathlib import Path

from test_serial import initial, ROOT, TOL


def oracle(rows, cols, tol, cap):
    old = initial(rows, cols)
    history = []
    for _ in range(cap):
        new = initial(rows, cols)
        residual = 0.0
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                v = (old[i-1][j] + old[i+1][j] + old[i][j-1] + old[i][j+1])/4
                new[i][j] = v
                residual = max(residual, abs(v-old[i][j]))
        history.append(residual)
        old = new
        if residual <= tol:
            break
    return old, history


def main():
    # Include equality with tol, odd/even stopping steps and a run hitting the cap.
    cases = [(3, 3, 25.0, 2000), (3, 3, .01, 2000), (3, 3, .01, 1),
             (5, 7, .1, 2000), (35, 37, .1, 7),
             (35, 37, .01, 2000), (35, 37, 1e-12, 2000)]
    configs = [('serial', 1)] + [(v, n) for v in ('critical', 'reduction') for n in (1, 2, 4)]
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        grid_path = Path(tmp)/'grid.csv'
        history_path = Path(tmp)/'history.csv'
        for rows, cols, tol, cap in cases:
            expected, history = oracle(rows, cols, tol, cap)
            for version, n in configs:
                cmd = [str(ROOT/'heat'), '--version', version, '--rows', str(rows),
                       '--cols', str(cols), '--steps', str(cap), '--tol', str(tol),
                       '--threads', str(n), '--dump', str(grid_path),
                       '--history', str(history_path)]
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
                fields = dict(v.split('=', 1) for v in proc.stdout.split())
                assert fields['ok'] == '1' and int(fields['N_actual']) == n, proc.stdout
                assert int(fields['K_actual']) == len(history), proc.stdout
                assert int(fields['converged']) == (history[-1] <= tol), proc.stdout
                assert abs(float(fields['final_residual'])-history[-1]) <= TOL, proc.stdout
                assert 0 <= float(fields['max_error']) <= TOL, proc.stdout
                with grid_path.open() as f:
                    actual = [[float(v) for v in row] for row in csv.reader(f)]
                assert len(actual) == rows and all(len(row) == cols for row in actual)
                assert all(math.isfinite(v) and -TOL <= v <= 100+TOL for row in actual for v in row)
                error = max(abs(actual[i][j]-expected[i][j]) for i in range(rows) for j in range(cols))
                assert error <= TOL, error
                with history_path.open() as f:
                    recorded = list(csv.DictReader(f))
                assert len(recorded) == len(history)
                for t, (r, value) in enumerate(zip(recorded, history), 1):
                    assert int(r['step']) == t and abs(float(r['residual'])-value) <= TOL
                # A separate ordinary run also tests repeated resets without history recording.
                p = subprocess.run(cmd[:-4]+['--repeat', '2'], check=True, capture_output=True,
                                   text=True, timeout=60)
                fields2 = dict(v.split('=', 1) for v in p.stdout.split())
                for key in ('K_actual', 'N_actual', 'converged', 'final_residual', 'checksum', 'max_error', 'ok'):
                    assert fields2[key] == fields[key], p.stdout
                print(f'PASS {version} {rows}x{cols} tol={tol} cap={cap} N={n} '
                      f'K_actual={len(history)} residual={history[-1]:.9g} '
                      f'converged={fields["converged"]} max_error={error:.3g}')
                count += 1
    invalid = [('--version', 'reduction'), ('--tol', 'nan'), ('--tol', '0'),
               ('--tol', '-.1'), ('--tol', '.1', '--steps', '2001'),
               ('--tol', '.1', '--steps', '0'), ('--tol', '.1', '--version', 'row'),
               ('--tol', '.1', '--history', 'unused.csv', '--repeat', '2')]
    for args in invalid:
        proc = subprocess.run([str(ROOT/'heat'), '--rows', '5', '--cols', '7', '--steps', '5', *args],
                              capture_output=True, timeout=5)
        assert proc.returncode == 2, args
    print(f'All {count} convergence tests and {len(invalid)} invalid-input tests passed.')


if __name__ == '__main__':
    main()
