import argparse
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

from benchmark_memory import ROOT, HEAT_FIELDS, heat_measure, sweep

FIELDS = ['placement', 'cores', 'cpus'] + HEAT_FIELDS


def configurations(topology, allowed):
    cores = {}
    for line in topology.splitlines():
        if not line or line.startswith('#'):
            continue
        cpu, core, socket = map(int, line.split(','))
        if cpu in allowed:
            if core < 0 or socket < 0:
                raise ValueError('CPU topology is unavailable')
            cores.setdefault((socket, core), []).append(cpu)
    groups = [sorted(cpus) for _, cpus in sorted(cores.items())]
    if len(groups) != 4 or any(len(cpus) != 2 for cpus in groups):
        raise ValueError('Expected four reported cores with two allowed CPUs each')
    if set(sum(groups, [])) != set(allowed) or len({socket for socket, _ in cores}) != 1:
        raise ValueError('Expected eight allowed CPUs on one reported socket')
    a, b, c, d = groups
    return [
        ('2_separate', 2, [a[0], b[0]]),
        ('2_siblings', 1, a),
        ('4_separate', 4, [a[0], b[0], c[0], d[0]]),
        ('4_siblings', 2, a + b),
        ('8_all', 4, a + b + c + d),
    ]


@contextmanager
def placement(cpus, display=False):
    old_mask = os.sched_getaffinity(0)
    env = dict(OMP_DYNAMIC='FALSE', OMP_PLACES=','.join('{%d}' % c for c in cpus),
               OMP_PROC_BIND='spread', OMP_DISPLAY_AFFINITY='TRUE' if display else 'FALSE',
               OMP_AFFINITY_FORMAT='thread=%n affinity=%A')
    old_env = {k: os.environ.get(k) for k in env}
    try:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != set(cpus):
            raise RuntimeError('Could not set requested CPU mask')
        os.environ.update(env)
        yield
    finally:
        os.sched_setaffinity(0, old_mask)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def check_placement(config):
    name, cores, cpus = config
    with placement(cpus, display=True):
        p = subprocess.run([str(ROOT/'heat'), '--version', 'persistent',
                            '--rows', '35', '--cols', '37', '--steps', '7',
                            '--threads', str(len(cpus))],
                           capture_output=True, text=True, timeout=30)
    found = sorted((int(t), int(c)) for t, c in
                   re.findall(r'thread=(\d+) affinity=(\d+)\s*$', p.stderr, re.M))
    expected = list(enumerate(cpus))
    fields = dict(item.split('=', 1) for item in p.stdout.split() if '=' in item)
    ok = (p.returncode == 0 and found == expected and fields.get('ok') == '1' and
          fields.get('N_actual') == str(len(cpus)) and fields.get('K_actual') == '7' and
          fields.get('max_error') == '0' and fields.get('previous_max_error') == '0')
    log = (f'{name}: cores={cores} cpus={",".join(map(str, cpus))}\n'
           + p.stderr + p.stdout + ('PASS\n' if ok else 'FAIL\n'))
    return ok, log


def measure(g, config, repeat, run):
    name, cores, cpus = config
    with placement(cpus):
        row = heat_measure(g, ('persistent', len(cpus)), repeat, run)
    return dict(placement=name, cores=cores, cpus=','.join(map(str, cpus)), **row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'results/smt')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--grids', type=int, nargs='+', default=[256, 512, 1024])
    p.add_argument('--target', type=float, default=.35)
    args = p.parse_args()
    if min(args.grids) < 3 or not 0 < args.target <= 5:
        p.error('Invalid grid or target')
    allowed = sorted(os.sched_getaffinity(0))
    topology = subprocess.check_output(['lscpu', '-p=CPU,CORE,SOCKET'], text=True)
    try:
        configs = configurations(topology, allowed)
    except ValueError as e:
        p.error(str(e))
    print('Allowed CPUs:', allowed, flush=True)
    print(topology, end='', flush=True)
    print('OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread OMP_PLACES=explicit',
          'OMP_WAIT_POLICY=' + os.environ.get('OMP_WAIT_POLICY', 'unset'), flush=True)
    if not args.check_only:
        args.out.mkdir(parents=True, exist_ok=True)
        for file in ('warmup.csv', 'timings.csv', 'affinity.txt', 'topology.txt'):
            if (args.out/file).exists():
                p.error('Existing run; choose a fresh output directory')
        (args.out/'topology.txt').write_text(topology)
    logs = []
    for config in configs:
        ok, log = check_placement(config)
        print(log, end='', flush=True)
        logs.append(log)
        if not ok:
            if not args.check_only:
                (args.out/'affinity.txt').write_text(''.join(logs))
            raise SystemExit('Placement or correctness failed')
    print('All 5 placement and two-buffer checks passed.', flush=True)
    if args.check_only:
        return
    (args.out/'affinity.txt').write_text(''.join(logs))
    groups = [(f'G={g}', configs, lambda cfg, r, i, g=g: measure(g, cfg, r, i))
              for g in sorted(set(args.grids))]
    sweep(args.out/'warmup.csv', args.out/'timings.csv', FIELDS, groups, args.target, 1)


if __name__ == '__main__':
    main()
