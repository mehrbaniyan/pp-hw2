import os
import tempfile
from pathlib import Path

from test_functional import python_reference, run, validate


def main():
    ns = [n for n in (1, 2, 3, 4, 8) if n <= len(os.sched_getaffinity(0))]
    count = 0
    for r, c in ((3, 3), (5, 7), (35, 37)):
        ref = python_reference(r, c)
        dims = ['--rows', str(r), '--cols', str(c)]
        for n in ns:
            p = run([*dims, '--version', 'fused', '--threads', str(n), '--repeat', '5'])
            assert p.returncode == 0, (p.stdout, p.stderr)
            fields = dict(x.split('=', 1) for x in p.stdout.split())
            validate(fields, ref)
            assert fields['rows'] == str(r) and fields['cols'] == str(c)
            assert fields['version'] == 'fused' and fields['repeat'] == '5'
            assert fields['N_actual'] == fields['N_requested'] == str(n)
            print(f"PASS fused {r}x{c} N={n} avg={fields['avg']} "
                  f"max={fields['max_temp']} change={fields['total_change']}")
            count += 1
    print(f'All {count} fused diagnostic statistics tests passed.')

    dims = ['--rows', '35', '--cols', '37']
    ref = python_reference(35, 37)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/'grids.bin')
        p = run([*dims, '--prepare', path])
        assert p.returncode == 0, (p.stdout, p.stderr)
        validate(dict(x.split('=', 1) for x in p.stdout.split()), ref)
        original = Path(path).read_bytes()
        count = 0
        for n in sorted({1, min(3, ns[-1]), ns[-1]}):
            p = run([*dims, '--version', 'fused', '--threads', str(n),
                     '--repeat', '3', '--profile', '--input', path])
            assert p.returncode == 0, (p.stdout, p.stderr)
            fields = dict(x.split('=', 1) for x in p.stdout.split())
            validate(fields, ref)
            assert fields['N_actual'] == fields['N_requested'] == str(n)
            assert fields['version'] == 'fused' and fields['repeat'] == '3'
            assert Path(path).read_bytes() == original
            print(f'PASS precomputed fused input N={n}')
            count += 1
    print(f'All {count} precomputed fused input tests passed.')

    invalid = [['--threads', '0'], ['--repeat', '0'], ['--instrument'],
               ['--profile'], ['--prepare', 'not_created.bin']]
    for args in invalid:
        p = run([*dims, '--version', 'fused', *args])
        assert p.returncode == 2, (args, p.stdout, p.stderr)
        print('PASS invalid fused', ' '.join(args))
    print(f'All {len(invalid)} fused invalid-input tests passed.')


if __name__ == '__main__':
    main()
