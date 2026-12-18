import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from adaptive_rule import build_rule, header, select_threshold


def main():
    def choose(bounds):
        return select_threshold([{'G': g, 'speedup_min': b}
                                 for g, b in zip((16, 32, 64), bounds)])

    assert choose((1.1, 1.2, 1.3)) == 16
    assert choose((1.2, 0.9, 1.1)) == 64
    assert choose((0.8, 1.0, 1.2)) == 64
    assert choose((1.2, 1.3, 0.9)) == 0
    assert choose((0.8, 0.9, 1.0)) == 0
    rule = json.loads((ROOT/'adaptive-rule.json').read_text())
    assert build_rule(ROOT/rule['training_file']) == rule
    assert (ROOT/'adaptive_rule.h').read_text() == header(rule)
    print('Adaptive rule selection and training provenance tests passed.')


if __name__ == '__main__':
    main()
