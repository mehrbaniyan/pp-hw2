import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from benchmark_false_sharing import measure


def main():
    threads = [n for n in (1, 2, 4, 8) if n <= len(os.sched_getaffinity(0))]
    count = 0
    for rows, cols in ((35, 66), (70, 130)):
        for n in threads:
            for k in (1, 2, 7):
                results = [measure(layout, rows, cols, k, n, 2, 1)
                           for layout in ('aligned', 'split')]
                assert all(r['status'] == 'ok' for r in results), results
                assert len({r['checksum'] for r in results}) == 1
                for r in results:
                    print(f"PASS {r['layout']} {rows}x{cols} K={k} N={n} "
                          f"shared={r['shared_lines_per_row']} max_error={r['max_error']}")
                    count += 1
    bad = [('bad',35,66,7,4,1), ('aligned',35,65,7,4,1),
           ('split',35,66,7,0,1), ('aligned',35,66,0,4,1)]
    for args in bad:
        p = subprocess.run([str(ROOT/'false_sharing'), *map(str,args)],
                           capture_output=True, text=True)
        assert p.returncode == 2, (args,p.stdout,p.stderr)
        print('PASS invalid', *args)
    print(f'All {count} false-sharing grid tests and {len(bad)} invalid-input tests passed.')


if __name__ == '__main__':
    main()
