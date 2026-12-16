#!/usr/bin/env python3
"""Independent small-grid oracle plus hand-calculated examples."""
import csv
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-10


def initial(r, c):
    grid = [[0.0] * c for _ in range(r)]
    grid[0][1:-1] = [100.0] * (c - 2)
    return grid


def oracle(r, c, k):
    old = initial(r, c)
    for _ in range(k):
        new = initial(r, c)
        for i in range(1, r - 1):
            for j in range(1, c - 1):
                new[i][j] = (old[i-1][j] + old[i+1][j] + old[i][j-1] + old[i][j+1]) / 4
        old = new
    return old


def check(r, c, k, expected, path):
    cmd = [str(ROOT / 'heat'), '--rows', str(r), '--cols', str(c), '--steps', str(k), '--dump', str(path)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    with path.open() as f:
        actual = [[float(x) for x in row] for row in csv.reader(f)]
    assert len(actual) == r and all(len(row) == c for row in actual), 'Shape mismatch'
    max_error = 0.0
    for i in range(r):
        for j in range(c):
            v = actual[i][j]
            assert math.isfinite(v) and -TOL <= v <= 100 + TOL, (i, j, v)
            if i in (0, r-1) or j in (0, c-1):
                assert v == initial_boundary(i, j, c), (i, j, v)
            max_error = max(max_error, abs(v - expected[i][j]))
    assert max_error <= TOL, max_error
    assert 'ok=1' in result.stdout, result.stdout
    print(f'PASS {r}x{c} K={k} max_error={max_error:.3g}')


def initial_boundary(i, j, c):
    return 100.0 if i == 0 and 0 < j < c-1 else 0.0


def main():
    cases = []
    cases.append((3, 3, 0, initial(3, 3)))
    for k in (1, 2, 7, 100):
        expected = initial(3, 3)
        expected[1][1] = 25.0
        cases.append((3, 3, k, expected))
    one = initial(5, 5)
    one[1][1:-1] = [25.0] * 3
    two = initial(5, 5)
    two[1][1:-1] = [31.25, 37.5, 31.25]
    two[2][1:-1] = [6.25] * 3
    cases += [(5, 5, 1, one), (5, 5, 2, two)]
    for r, c in ((5, 7), (35, 37)):
        for k in (1, 2, 7):
            cases.append((r, c, k, oracle(r, c, k)))
    with tempfile.TemporaryDirectory() as tmp:
        for r, c, k, expected in cases:
            check(r, c, k, expected, Path(tmp) / 'grid.csv')
    for args in (['--rows','2','--cols','3','--steps','1'], ['--rows','3','--cols','3','--steps','-1']):
        p = subprocess.run([str(ROOT/'heat'), *args], capture_output=True, timeout=5)
        assert p.returncode == 2, args
    print(f'All {len(cases)} grid tests and 2 invalid-input tests passed.')


if __name__ == '__main__':
    main()
