"""Linux Verthash + SHA3t supervisor. Invoked by ccminer before CUDA startup."""
import argparse
import os
import signal
import subprocess
import tempfile
import threading


def parse_args(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("ccminer")
    p.add_argument('-a', '--algo', choices=['verthash'], required=True)
    p.add_argument('--dual-algo', choices=['sha3t'], required=True)
    for flag, name in [('-o', 'url'), ('-u', 'user'), ('-p', 'pass')]:
        p.add_argument(flag, '--' + name, dest=name, required=name != 'pass', default='x')
        p.add_argument('--dual-' + name, required=name != 'pass', default='x')
    p.add_argument('-d', '--devices')
    p.add_argument('-i', '--intensity')
    p.add_argument('--dual-intensity')
    p.add_argument('--verthash-data')
    p.add_argument('--auto-tune', action='store_true')
    args = p.parse_args(argv)
    for value in (args.intensity, args.dual_intensity):
        if value is not None:
            try:
                if not all(8 <= float(v) <= 25 for v in value.split(',')):
                    raise ValueError
            except ValueError:
                p.error('intensity must be 8 to 25 per device')
    return args


def command(a, secondary):
    prefix = 'dual_' if secondary else ''
    cmd = [a.ccminer]
    for flag, name in [('-a', 'algo'), ('-o', 'url'), ('-u', 'user'),
                       ('-p', 'pass'), ('-i', 'intensity')]:
        value = getattr(a, prefix + name)
        if value is not None:
            cmd.extend([flag, value])
    if a.devices:
        cmd.extend(['-d', a.devices])
    if secondary:
        cmd.extend(['-b', '0'])
    elif a.verthash_data:
        cmd.extend(['--verthash-data', a.verthash_data])
    return cmd


def tune(duty, rate, baseline):
    if rate < baseline * .95:
        return max(5, duty - 5)
    if rate >= baseline * .98:
        return min(100, duty + 5)
    return duty


def supervise(a, control):
    stop = threading.Event()
    children = []
    ready = threading.Event()
    duty = 50

    def log_primary(pipe):
        nonlocal duty
        samples = []
        baseline = None
        for line in pipe:
            if not line.startswith('CCMINER_VH_RATE '):
                print('[verthash]', line.rstrip(), flush=True)
                continue
            rate = int(line.split()[1])
            if rate <= 0:
                continue
            samples.append(rate)
            if len(samples) < 3:
                continue
            rate = sum(samples) / len(samples)
            samples.clear()
            if baseline is None:
                baseline = rate
                ready.set()
            else:
                duty = tune(duty, rate, baseline)
                os.pwrite(control.fileno(), bytes([duty]), 0)
            print(f'[dual] baseline {baseline:.0f} H/s, SHA3t duty {duty}%', flush=True)

    def log_secondary(pipe):
        for line in pipe:
            print('[sha3t]', line.rstrip(), flush=True)

    def launch(secondary):
        env = os.environ.copy()
        fds = ()
        if a.auto_tune:
            if secondary:
                fds = (control.fileno(),)
                env['CCMINER_SHA3T_DUTY_FD'] = str(fds[0])
            else:
                env['CCMINER_VH_REPORT'] = '1'
        child = subprocess.Popen(command(a, secondary), env=env, pass_fds=fds,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors='replace', start_new_session=True)
        children.append(child)
        reader = threading.Thread(target=log_secondary if secondary else log_primary,
                                  args=(child.stdout,), daemon=True)
        reader.start()
        readers.append(reader)

    readers = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        os.pwrite(control.fileno(), bytes([duty]), 0)
        launch(False)
        while not stop.is_set():
            for child in children:
                if child.poll() is not None:
                    return child.returncode or 1
            if len(children) == 1 and (not a.auto_tune or ready.is_set()):
                launch(True)
            stop.wait(.2)
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for reader in readers:
            reader.join(timeout=1)


if __name__ == '__main__':
    with tempfile.TemporaryFile() as control:
        raise SystemExit(supervise(parse_args(), control))
