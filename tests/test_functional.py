import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT/'heat'
ENV = dict(os.environ, OMP_DYNAMIC='FALSE')
KEYS = ('avg', 'max_temp', 'total_change')


def python_reference(r, c):
    previous = [[0.0]*c for _ in range(r)]
    previous[0][1:-1] = [100.0]*(c-2)
    current = [row[:] for row in previous]
    for _ in range(100):
        for i in range(1, r-1):
            for j in range(1, c-1):
                current[i][j] = .25*(previous[i-1][j]+previous[i+1][j]+
                                      previous[i][j-1]+previous[i][j+1])
        previous, current = current, previous
    # After the final swap, previous contains timestep 100, current 99.
    values = [previous[i][j] for i in range(1,r-1) for j in range(1,c-1)]
    changes = [abs(previous[i][j]-current[i][j]) for i in range(1,r-1) for j in range(1,c-1)]
    return dict(avg=math.fsum(values)/len(values), max_temp=max(values),
                total_change=math.fsum(changes))


def run(args):
    return subprocess.run([str(HEAT),'--diagnostic',*args], env=ENV,
                          capture_output=True, text=True, timeout=30)


def validate(fields, ref):
    assert fields['ok'] == '1', fields
    for k in KEYS:
        v = float(fields[k])
        assert math.isfinite(v) and abs(v-ref[k]) <= 1e-10*max(1.0,abs(ref[k])), (k,v,ref[k])


def main():
    count = 0
    ns = sorted({n for n in (1,2,3,4,8) if n <= len(os.sched_getaffinity(0))})
    for r,c in [(3,3),(5,7),(35,37)]:
        ref = python_reference(r,c)
        dims = ['--rows',str(r),'--cols',str(c)]
        for v,n in [('serial',1)] + [(v,n) for n in ns for v in ('data','sections')]:
            p = run([*dims,'--version',v,'--threads',str(n),'--repeat','5'])
            assert p.returncode == 0, (p.stdout,p.stderr)
            fields = dict(x.split('=',1) for x in p.stdout.split())
            validate(fields,ref)
            assert fields['rows'] == str(r) and fields['cols'] == str(c)
            assert fields['version'] == v and fields['repeat'] == '5'
            assert fields['N_actual'] == fields['N_requested'] == str(n)
            print(f'PASS {v} {r}x{c} N={n} avg={fields["avg"]} max={fields["max_temp"]} change={fields["total_change"]}')
            count += 1
    print(f'All {count} diagnostic statistics tests passed.')
    # Test the separate profiling input and instrumentation on a rectangle.
    dims = ['--rows','35','--cols','37']
    ref = python_reference(35,37)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/'grids.bin')
        p = run([*dims,'--prepare',path])
        assert p.returncode == 0, (p.stdout,p.stderr)
        validate(dict(x.split('=',1) for x in p.stdout.split()),ref)
        for v,n in [('serial',1),('data',min(3,ns[-1])),('sections',min(3,ns[-1]))]:
            p = run([*dims,'--version',v,'--threads',str(n),'--repeat','3','--profile','--input',path])
            assert p.returncode == 0, (p.stdout,p.stderr)
            validate(dict(x.split('=',1) for x in p.stdout.split()),ref)
            print(f'PASS precomputed diagnostic input {v} N={n}')
        p = run(['--rows','5','--cols','7','--profile','--input',path])
        assert p.returncode != 0
        print('PASS reject mismatched precomputed dimensions')
    n = min(3,ns[-1])
    p = run([*dims,'--version','sections','--threads',str(n),'--instrument'])
    assert p.returncode == 0, (p.stdout,p.stderr)
    lines = p.stdout.splitlines()
    assert len(lines) == 4
    validate(dict(x.split('=',1) for x in lines[0].split()),ref)
    names = set()
    for line in lines[1:]:
        data = dict(x.split('=',1) for x in line.split())
        names.add(data['section'])
        assert 0 <= int(data['thread']) < n and float(data['elapsed_s']) > 0
    assert names == {'average','max','total_change'}
    print('PASS instrumented sections')
    invalid = [['--version','serial','--threads','2'], ['--version','data','--threads','0'],
               ['--rows','2'], ['--repeat','0'], ['--profile'],
               ['--version','data','--instrument'], ['--version','sections','--instrument','--repeat','2']]
    for args in invalid:
        p = run([*dims,*args])
        assert p.returncode == 2, (args,p.stdout,p.stderr)
        print('PASS invalid diagnostic', ' '.join(args))
    print(f'All {len(invalid)} diagnostic invalid-input tests passed.')


if __name__ == '__main__':
    main()
