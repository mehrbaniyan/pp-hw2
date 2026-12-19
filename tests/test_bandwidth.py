import argparse
import subprocess

p = argparse.ArgumentParser()
p.add_argument('binary')
args = p.parse_args()

count = 0
for elements in (17, 1025, 65537):
    for n in (1, 2, 4):
        for repeat in (1, 2, 7):
            cmd = [args.binary, str(elements), str(n), str(repeat)]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
            fields = dict(v.split('=', 1) for v in result.stdout.split())
            scalar = 2 + (repeat-1) % 2
            expected = sum(i % 97 * .25 + scalar * (i % 89 * .5) for i in range(elements))
            assert int(fields['N_actual']) == n and fields['ok'] == '1'
            assert float(fields['checksum']) == expected and float(fields['max_error']) == 0
            print(f'PASS elements={elements} N={n} repeat={repeat} max_error=0')
            count += 1
for inputs in (['0', '1', '1'], ['17', '0', '1'], ['17', '1', '0'], ['-1', '1', '1']):
    result = subprocess.run([args.binary, *inputs], capture_output=True)
    assert result.returncode == 2, inputs
    print('PASS invalid', ' '.join(inputs))
print(f'All {count} bandwidth checks and 4 invalid-input tests passed.')
