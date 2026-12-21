"""Explicit hardware test: python3 tests/dual_gpu.py BINARY VERTHASH_DAT."""
import argparse
import hashlib
import json
import signal
import socket
import subprocess
import sys
import threading
import time


def sha256d(data):
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def check_sha3t(params):
    _, _, extra, ntime, nonce = params
    root = sha256d(bytes.fromhex('01abcd' + extra + '02'))
    data = (bytes.fromhex('00000020' + '00' * 32) + root + bytes.fromhex(ntime)[::-1]
            + bytes.fromhex('ffff001d') + bytes.fromhex(nonce)[::-1])
    for _ in range(3):
        data = hashlib.sha3_256(data).digest()
    return int.from_bytes(data, 'little') < (0xffff << 208) * 200


def serve(listener, secondary, done):
    conn, _ = listener.accept()
    with conn, conn.makefile() as lines:
        def send(**fields):
            conn.sendall((json.dumps(fields) + '\n').encode())
        for line in lines:
            req = json.loads(line)
            method = req['method']
            result = True
            if method == 'mining.subscribe':
                result = [[['mining.notify', 'session']], 'abcd', 4]
            if method == 'mining.submit':
                result = not secondary or check_sha3t(req['params'])
                print('SHA3t verified' if secondary else 'Verthash received', result, flush=True)
                if result:
                    done.set()
            send(id=req['id'], result=result, error=None)
            if method == 'mining.authorize':
                send(id=None, method='mining.set_difficulty', params=[.005 if secondary else .05])
                send(id=None, method='mining.notify', params=[
                    '1', '00'*32, '01', '02', [], '20000000', '1d00ffff',
                    format(int(time.time()), '08x'), True])


def main(binary, dataset, seconds=0, intensity=20, primary=None, duty=None, blocks=None, reserve=0, stop_temp=86):
    urls = []
    events = [threading.Event(), threading.Event()]
    for i, event in enumerate(events):
        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        urls.append('stratum+tcp://127.0.0.1:' + str(listener.getsockname()[1]))
        threading.Thread(target=serve, args=(listener, i, event), daemon=True).start()
    cmd = [binary, '-a', 'verthash', '-d', '0', '-b', '0',
                             '-o', urls[0], '-u', 'local', '-p', 'x', '--dual-algo', 'sha3t',
                             '--dual-url', urls[1], '--dual-user', 'local2', '--dual-intensity',
                             str(intensity), '--verthash-data', dataset]
    cmd.extend(['--dual-reserve', str(reserve)])
    if blocks is not None:
        cmd.extend(['--dual-blocks', str(blocks)])
    if primary:
        cmd.extend(['-i', str(primary)])
    if duty is None:
        cmd.append('--auto-tune')
    else:
        cmd.extend(['--dual-duty', str(duty)])
    proc = subprocess.Popen(cmd)
    try:
        for tick in range(seconds or 100):
            if tick % 3 == 0:
                value = subprocess.check_output([
                    'nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu,clocks.sm',
                    '--format=csv,noheader,nounits'], text=True).strip()
                print("GPU temp C, SM MHz:", value, flush=True)
                if int(value.split(',')[0]) >= stop_temp:
                    print("Temperature stop", flush=True)
                    return 2
            if proc.poll() is not None or (not seconds and all(e.is_set() for e in events)):
                break
            time.sleep(1)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 0 if all(e.is_set() for e in events) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("dataset")
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--intensity", type=int, default=20)
    parser.add_argument("--primary", type=int)
    parser.add_argument("--stop-temp", type=int, default=86)
    parser.add_argument("--reserve", type=int, default=0)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--duty", type=int)
    sys.exit(main(**vars(parser.parse_args())))
