import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRIDS = (16, 32, 64, 128, 256, 512, 1024)


def select_threshold(points):
    # Require the entire remaining range to have a speedup above one.
    for i, point in enumerate(points):
        if all(p['speedup_min'] > 1 for p in points[i:]):
            return point['G']
    return 0  # No dependable crossover: use serial.


def build_rule(source):
    from plot_break_even import summarize

    data = source.read_text(encoding='utf-8')
    rows = list(csv.DictReader(io.StringIO(data)))
    if len(rows) != len(GRIDS)*6 or any(
        not 0 <= float(r['max_error']) <= 1e-10 or int(r['repeat']) < 1
        for r in rows
    ):
        raise ValueError('Expected complete, correct break-even trials')
    points = summarize(rows)
    if tuple(p['G'] for p in points) != GRIDS or points[0]['N'] < 2:
        raise ValueError('Expected all seven training grids with N=H >= 2')
    training = [{key: p[key] for key in ('G', 'speedup', 'speedup_min', 'speedup_max')}
                for p in points]
    if not all(math.isfinite(p[key]) and p[key] > 0
               for p in training for key in ('speedup', 'speedup_min', 'speedup_max')):
        raise ValueError('Invalid speedup range')
    try:
        name = source.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        raise ValueError('Keep the training CSV inside the project')
    return {
        'training_file': name,
        'training_sha256_lf': hashlib.sha256(data.encode('utf-8')).hexdigest(),
        'K': 100,
        'H': points[0]['N'],
        'criterion': 'Smallest G with serial_min/persistent_max > 1 at G and every larger training size; 0 means serial only.',
        'threshold': select_threshold(training),
        'training': training,
    }


def header(rule):
    return ('#ifndef ADAPTIVE_RULE_H\n#define ADAPTIVE_RULE_H\n\n'
            '/* Generated from the break-even trials by scripts/adaptive_rule.py. */\n'
            f"#define ADAPTIVE_GRID {rule['threshold']}\n\n#endif\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('training', type=Path)
    parser.add_argument('--check', action='store_true',
                        help='Verify the frozen JSON and header without changing them')
    args = parser.parse_args()
    try:
        rule = build_rule(args.training)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    json_path = ROOT/'adaptive-rule.json'
    header_path = ROOT/'adaptive_rule.h'
    if args.check:
        if json.loads(json_path.read_text()) != rule or header_path.read_text() != header(rule):
            raise SystemExit('Frozen rule does not match the supplied training data')
    else:
        for path, content in ((json_path, json.dumps(rule, indent=2)+'\n'),
                              (header_path, header(rule))):
            if not path.exists() or path.read_text() != content:
                path.write_text(content, encoding='utf-8')
    for p in rule['training']:
        print(f"G={p['G']:4d} S={p['speedup']:.3f} "
              f"range={p['speedup_min']:.3f}-{p['speedup_max']:.3f}")
    print(f"H={rule['H']} K={rule['K']} threshold={rule['threshold']}"
          + (' (serial only)' if rule['threshold'] == 0 else ''))
    print('Frozen rule verified' if args.check else 'Saved adaptive-rule.json and adaptive_rule.h')


if __name__ == '__main__':
    main()
