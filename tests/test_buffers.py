import csv
import math
import subprocess
import tempfile
from pathlib import Path

from test_serial import oracle, ROOT, TOL
from test_convergence import oracle as convergence_oracle


def error(path, expected):
    with path.open() as f:
        grid = [[float(v) for v in row] for row in csv.reader(f)]
    rows, cols = len(expected), len(expected[0])
    assert len(grid) == rows and all(len(row) == cols for row in grid)
    assert all(math.isfinite(v) and -TOL <= v <= 100+TOL for row in grid for v in row)
    return max(abs(grid[i][j]-expected[i][j]) for i in range(rows) for j in range(cols))


def check(rows, cols, cap, version, n, extra, directory, steps=None):
    if steps is None:
        steps = cap
    final_path = directory/'current.csv'
    previous_path = directory/'previous.csv'
    cmd = [str(ROOT/'heat'), '--rows', str(rows), '--cols', str(cols),
           '--steps', str(cap), '--version', version, '--threads', str(n),
           '--repeat', '2', '--dump', str(final_path),
           '--dump-previous', str(previous_path), *extra]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    fields = dict(v.split('=', 1) for v in p.stdout.split())
    assert fields['ok'] == '1' and int(fields['K_actual']) == steps, p.stdout
    assert 0 <= float(fields['max_error']) <= TOL, p.stdout
    assert 0 <= float(fields['previous_max_error']) <= TOL, p.stdout
    final_error = error(final_path, oracle(rows, cols, steps))
    previous_error = error(previous_path, oracle(rows, cols, max(0, steps-1)))
    assert final_error <= TOL and previous_error <= TOL, (cmd, final_error, previous_error)
    print(f'PASS both buffers {version} {rows}x{cols} K={steps} N={n} '
          f'{" ".join(extra)} current_error={final_error:.3g} previous_error={previous_error:.3g}')


def main():
    configs = [('serial', 1, [])]
    configs += [(v, n, []) for v in ('row', 'column', 'persistent', 'persistent_explicit') for n in (1, 4)]
    configs += [('row', 4, ['--schedule', s])
                for s in ('static', 'static,1', 'dynamic,1', 'dynamic,16', 'guided,1')]
    configs += [('tiled', 4, ['--tile', str(b)]) for b in (16, 32, 64)]
    configs += [('adaptive', 4, [])]
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for rows, cols in ((5, 7), (35, 37)):
            for k in (0, 1, 2, 7):
                for version, n, extra in configs:
                    check(rows, cols, k, version, n, extra, directory)
                    count += 1
        # Exercise the parallel branch of the original frozen adaptive rule.
        for k in (0, 1, 2, 7):
            check(256, 256, k, 'adaptive', 4, [], directory)
            count += 1
        # Early stopping (including equality with tol), odd/even K and reaching a cap.
        for rows, cols, tol, cap in ((3, 3, 25.0, 2000), (3, 3, .01, 2000),
                                     (35, 37, .1, 7), (5, 7, .1, 2000)):
            _, history = convergence_oracle(rows, cols, tol, cap)
            for version, n in [('serial', 1), ('critical', 1), ('critical', 4),
                               ('reduction', 1), ('reduction', 4)]:
                check(rows, cols, cap, version, n, ['--tol', str(tol)],
                      directory, steps=len(history))
                count += 1
        # Dump paths must be distinct; profiling must not enable the extra check.
        path = str(directory/'same.csv')
        base = [str(ROOT/'heat'), '--rows', '5', '--cols', '7', '--steps', '7']
        for args in (['--dump', path, '--dump-previous', path],
                     ['--tol', '.1', '--history', path, '--dump-previous', path],
                     ['--profile', '--dump-previous', path]):
            p = subprocess.run(base + args, capture_output=True, timeout=10)
            assert p.returncode == 2, args
        p = subprocess.run(base + ['--profile'], check=True, capture_output=True,
                           text=True, timeout=10)
        fields = dict(v.split('=', 1) for v in p.stdout.split())
        assert fields['ok'] == '1' and fields['max_error'] == 'NA'
        assert 'previous_max_error' not in fields
    print(f'All {count} two-buffer grid tests, 3 invalid-input tests and 1 profiling-mode check passed.')


if __name__ == '__main__':
    main()
