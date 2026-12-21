"""Optional integration test: python3 tests/dual_api_gpu.py BINARY VERTHASH_DAT.

Runs ccminer in dual Verthash + SHA3t mode against two local mock stratum pools
on loopback, with the API bound to 127.0.0.1:<free port> in binary+http mode,
then polls the binary "summary" over TCP and GET /api/v1/summary over HTTP.

Asserts (both interfaces): ALGO2=sha3t, KHS2/ACC2/REJ2 present, RATIO in 1..44,
FUSED_AUTO=1 and the matching JSON summary.dual fields (algo, hashrate_hs,
accepted/rejected, fused_ratio, fused_auto). Retries while the miner starts up,
waits for nonzero paired dual rates, prints one sample of each, then SIGINTs the
miner (wait, then kill) after at most 60 seconds.

GPU0 temperature is read from nvidia-smi once per second; the test hard-stops at
86 C while the miner itself pauses at --max-temp 79 / resumes at --resume-temp 72.
"""
import argparse
import json
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from dual_gpu import serve

API_HOST = "127.0.0.1"
STOP_TEMP = 86
MAX_RUNTIME = 60
POLL_INTERVAL = 1.0


def free_port():
    listener = socket.socket()
    listener.bind((API_HOST, 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    listener.close()
    return port


def gpu_temp_c():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip()
    except Exception:
        return None
    if not out:
        return None
    try:
        return int(out.split(",")[0])
    except ValueError:
        return None


def tcp_summary(port, timeout=3.0):
    sock = socket.create_connection((API_HOST, port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(b"summary\n")
        chunks = []
        while True:
            try:
                data = sock.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
            if b"|" in b"".join(chunks):
                break
        return b"".join(chunks).decode(errors="replace")
    finally:
        sock.close()


def parse_summary(text):
    fields = {}
    for part in text.strip().strip("|").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k] = v
    return fields


def http_summary(port, timeout=5.0):
    url = "http://%s:%d/api/v1/summary" % (API_HOST, port)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def to_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def check_dual(tcp_text, http_json):
    """Assert dual/sha3t fields on both interfaces; return (ok, [reasons])."""
    fields = parse_summary(tcp_text)
    summary = http_json.get("summary", {}) if isinstance(http_json, dict) else {}
    dual = summary.get("dual", {}) if isinstance(summary, dict) else {}

    checks = [
        ("TCP ALGO2=sha3t", fields.get("ALGO2") == "sha3t"),
        ("JSON summary.dual.algo=sha3t", dual.get("algo") == "sha3t"),
        ("TCP KHS2 nonzero", to_float(fields.get("KHS2")) > 0),
        ("JSON summary.dual.hashrate_hs nonzero", to_float(dual.get("hashrate_hs")) > 0),
        ("TCP ACC2 present", "ACC2" in fields),
        ("TCP REJ2 present", "REJ2" in fields),
        ("JSON summary.dual.accepted present", "accepted" in dual),
        ("JSON summary.dual.rejected present", "rejected" in dual),
        ("TCP RATIO in 1..44", 1 <= to_int(fields.get("RATIO")) <= 44),
        ("JSON summary.dual.fused_ratio in 1..44", 1 <= to_int(dual.get("fused_ratio")) <= 44),
        ("TCP FUSED_AUTO=1", fields.get("FUSED_AUTO") == "1"),
        ("JSON summary.dual.fused_auto true", dual.get("fused_auto") is True),
    ]
    reasons = [name for name, ok in checks if not ok]
    return (not reasons), reasons


def main(binary, dataset, seconds=MAX_RUNTIME, stop_temp=STOP_TEMP):
    urls = []
    events = [threading.Event(), threading.Event()]
    for i, event in enumerate(events):
        listener = socket.socket()
        listener.bind((API_HOST, 0))
        listener.listen(1)
        urls.append("stratum+tcp://127.0.0.1:" + str(listener.getsockname()[1]))
        threading.Thread(target=serve, args=(listener, i, event), daemon=True).start()

    api_port = free_port()
    cmd = [
        binary, "-a", "verthash", "-d", "0",
        "-o", urls[0], "-u", "local", "-p", "x",
        "--dual-algo", "sha3t",
        "--dual-url", urls[1], "--dual-user", "local2",
        "--dual-intensity", "21",
        "--verthash-data", dataset,
        "--dual-fused", "44",
        "--auto-tune",
        "-i", "15",
        "--max-temp", "79",
        "--resume-temp", "72",
        "--api-mode", "both",
        "-b", "%s:%d" % (API_HOST, api_port),
    ]
    print("START", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)

    tcp_sample = None
    http_sample = None
    ok = False
    reasons = []
    deadline = time.time() + seconds
    try:
        while time.time() < deadline:
            temp = gpu_temp_c()
            if temp is not None:
                print("GPU0 temp C:", temp, flush=True)
                if temp >= stop_temp:
                    print("Hard-stop: GPU0 at %d C >= %d C" % (temp, stop_temp), flush=True)
                    return 2

            tcp_text = None
            http_json = None
            try:
                tcp_text = tcp_summary(api_port)
            except Exception as exc:
                print("TCP summary retry: %s" % exc, flush=True)
            try:
                http_json = http_summary(api_port)
            except Exception as exc:
                print("HTTP summary retry: %s" % exc, flush=True)

            if tcp_text and http_json is not None:
                tcp_sample = tcp_text
                http_sample = http_json
                ok, reasons = check_dual(tcp_text, http_json)
                if ok:
                    print("TCP summary sample:\n%s" % tcp_text, flush=True)
                    print("HTTP summary sample:\n%s" % json.dumps(http_json, indent=2), flush=True)
                    break

            if proc.poll() is not None:
                print("Miner exited early, returncode=%s" % proc.returncode, flush=True)
                break
            time.sleep(POLL_INTERVAL)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    if not ok:
        if tcp_sample is not None:
            print("LAST TCP summary sample:\n%s" % tcp_sample, flush=True)
        if http_sample is not None:
            print("LAST HTTP summary sample:\n%s" % json.dumps(http_sample, indent=2), flush=True)
        if reasons:
            print("FAILURE: unmet dual checks: %s" % ", ".join(reasons), flush=True)
        else:
            print("FAILURE: no nonzero paired dual rates observed before shutdown", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optional dual Verthash+SHA3t API summary integration test.")
    parser.add_argument("binary")
    parser.add_argument("dataset")
    parser.add_argument("--seconds", type=int, default=MAX_RUNTIME,
                        help="maximum runtime in seconds (default %d)" % MAX_RUNTIME)
    parser.add_argument("--stop-temp", type=int, default=STOP_TEMP,
                        help="hard-stop GPU0 temperature in C (default %d)" % STOP_TEMP)
    args = parser.parse_args()
    sys.exit(main(args.binary, args.dataset, seconds=args.seconds, stop_temp=args.stop_temp))
