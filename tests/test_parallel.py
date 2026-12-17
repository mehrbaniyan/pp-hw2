import csv
import math
import subprocess
import tempfile
from pathlib import Path

from test_serial import oracle, ROOT, TOL


def main():
    cases = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'grid.csv'
        for rows, cols in ((3, 3), (5, 5), (5, 7), (35, 37), (70, 133)):
            for k in (1, 2, 7):
                expected = oracle(rows, cols, k)
                for version, schedule, tile in [("row", None, None), ("column", None, None), ("persistent", None, None), ("persistent_explicit", None, None)] + [
                    ("row", s, None) for s in ("static", "static,1", "dynamic,1", "dynamic,16", "guided,1")] + [
                    ("tiled", None, b) for b in (16, 32, 64)]:
                    if rows == 70 and version not in ("tiled", "persistent", "persistent_explicit"):
                        continue
                    for n in (1, 2, 4):
                        cmd = [str(ROOT/'heat'), '--rows', str(rows), '--cols', str(cols),
                               '--steps', str(k), '--version', version, '--threads', str(n),
                               '--repeat', '2', '--dump', str(path)]
                        if schedule:
                            cmd += ['--schedule', schedule]
                        if tile:
                            cmd += ['--tile', str(tile)]
                        p = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
                        fields = dict(v.split('=', 1) for v in p.stdout.split())
                        assert int(fields['N_actual']) == n and fields['ok'] == '1', p.stdout
                        assert float(fields['max_error']) <= TOL, p.stdout
                        if schedule:
                            name, _, chunk = schedule.partition(',')
                            assert fields['schedule'] == name and fields['chunk'] == (chunk or 'NA'), p.stdout
                        if tile:
                            assert fields['tile'] == str(tile), p.stdout
                        with path.open() as f:
                            grid = [[float(x) for x in row] for row in csv.reader(f)]
                        assert len(grid) == rows and all(len(row) == cols for row in grid)
                        assert all(math.isfinite(v) for row in grid for v in row)
                        error = max(abs(grid[i][j]-expected[i][j]) for i in range(rows) for j in range(cols))
                        assert error <= TOL, error
                        print(f'PASS {version} {tile or schedule or "default"} {rows}x{cols} K={k} N={n} max_error={error:.3g}')
                        cases += 1
    print(f'All {cases} parallel grid tests passed.')


if __name__ == '__main__':
    main()
