"""Process-wide voluntary and involuntary context switches from GNU time."""

from pathlib import Path
import shutil

SWITCH_FIELDS = ('voluntary_context_switches', 'involuntary_context_switches',
                 'context_switches_total')


def check_time(path):
    if shutil.which(path) is None:
        raise ValueError(f'GNU time not found: {path} (install the time package)')


def timed_command(time_bin, log, command):
    return [time_bin, '-v', '-o', str(log), *command]


def read_switches(log):
    try:
        lines = Path(log).read_text().splitlines()
    except OSError:
        return {}
    values = {}
    labels = {'Voluntary context switches': SWITCH_FIELDS[0],
              'Involuntary context switches': SWITCH_FIELDS[1]}
    exit_status = None
    for line in lines:
        label, sep, value = line.strip().partition(':')
        if not sep:
            continue
        if label == 'Exit status':
            exit_status = value.strip()
        if label in labels:
            try:
                count = int(value.strip())
                if count < 0:
                    return {}
                values[labels[label]] = count
            except ValueError:
                return {}
    if exit_status != '0' or any(key not in values for key in SWITCH_FIELDS[:2]):
        return {}
    values[SWITCH_FIELDS[2]] = sum(values.values())
    return values
