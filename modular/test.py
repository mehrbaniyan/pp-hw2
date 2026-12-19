import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ('test_serial', 'test_parallel', 'test_convergence', 'test_adaptive',
         'test_functional', 'test_fused', 'test_buffers')
ENV = dict(os.environ, OMP_DYNAMIC='FALSE')


def run(binary, args):
    p = subprocess.run([str(binary), *args], env=ENV, capture_output=True,
                       text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f'{binary} {args}: {p.stdout} {p.stderr}')
    fields = dict(x.split('=', 1) for x in p.stdout.splitlines()[0].split())
    if fields.pop('ok') != '1':
        raise ValueError(p.stdout)
    fields.pop('time_s', None)
    return fields


def original_tests(binary, directory):
    # The existing tests expect heat and adaptive-rule.json beside tests/.
    shutil.copytree(ROOT/'tests', directory/'tests',
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(binary, directory/'heat')
    shutil.copy2(ROOT/'adaptive-rule.json', directory/'adaptive-rule.json')
    for name in TESTS:
        print(f'Running {binary.name}: {name}', flush=True)
        subprocess.run([sys.executable, str(directory/'tests'/f'{name}.py')],
                       env=ENV, check=True)


def compare(binary, directory):
    ref = ROOT/'heat'
    n = min(4, len(os.sched_getaffinity(0)))
    cases = [('serial', 1, []), ('row', n, []), ('column', n, []),
             ('row', n, ['--schedule', 'dynamic,1']),
             ('tiled', n, ['--tile', '32']), ('persistent', n, []),
             ('persistent_explicit', n, []), ('adaptive', n, [])]
    count = 0
    for r, c, k in [(35, 37, 7), (70, 133, 2), (256, 256, 3)]:
        for version, threads, opts in cases:
            args = ['--rows', str(r), '--cols', str(c), '--steps', str(k),
                    '--version', version, '--threads', str(threads), *opts]
            outputs = []
            for executable in (ref, binary):
                a, b = directory/'current.csv', directory/'previous.csv'
                fields = run(executable, args + ['--dump', str(a), '--dump-previous', str(b)])
                outputs.append((fields, a.read_bytes(), b.read_bytes()))
            if outputs[0] != outputs[1]:
                raise ValueError(f'Grid mismatch: {args}')
            count += 1
    for version, threads in [('serial', 1), ('critical', n), ('reduction', n)]:
        args = ['--rows', '17', '--cols', '19', '--steps', '500', '--tol', '0.1',
                '--version', version, '--threads', str(threads)]
        outputs = []
        for executable in (ref, binary):
            a, b, h = (directory/file for file in ('current.csv', 'previous.csv', 'history.csv'))
            fields = run(executable, args + ['--dump', str(a), '--dump-previous', str(b),
                                            '--history', str(h)])
            outputs.append((fields, a.read_bytes(), b.read_bytes(), h.read_bytes()))
        if outputs[0] != outputs[1]:
            raise ValueError(f'Convergence mismatch: {args}')
        count += 1
    print(f'All {count} direct grid and residual-history comparisons passed.', flush=True)

    for version, threads in [('serial', 1), ('data', n), ('sections', n), ('fused', n)]:
        args = ['--diagnostic', '--rows', '70', '--cols', '133',
                '--version', version, '--threads', str(threads), '--repeat', '2']
        a, b = run(ref, args), run(binary, args)
        for key in ('avg', 'max_temp', 'total_change'):
            if not math.isclose(float(a.pop(key)), float(b.pop(key)), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f'Diagnostic mismatch: {args} {key}')
        if a != b:
            raise ValueError(f'Diagnostic metadata mismatch: {args}')
    print('All 4 direct diagnostic comparisons passed.', flush=True)


def main():
    if not (ROOT/'heat').is_file():
        raise SystemExit('Build the original heat executable first (make heat at repository root).')
    if len(sys.argv) < 2:
        raise SystemExit('Usage: test.py BINARY [BINARY ...]')
    for path in sys.argv[1:]:
        binary = Path(path).resolve()
        print(f'Checking {binary}', flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            original_tests(binary, directory)
            compare(binary, directory)
        print(f'All tests passed for {binary.name}.', flush=True)


if __name__ == '__main__':
    main()
