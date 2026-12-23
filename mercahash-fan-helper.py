"""Linux MercaHash fan watchdog. Start with sudo /usr/bin/python3 -I -S."""
import ctypes as c
import os
import re
import select
import signal
import socket
import struct
import sys
import time

LEASE = 3.0
POLL = 0.25
IDLE_EXIT = 120.0


def log(message):
    try:
        print(message, flush=True)
    except OSError:
        pass


class NVML:
    def __init__(self, uuid):
        # Only the system driver is loaded. Never import modules from the miner.
        self.lib = c.CDLL("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1")
        self.dev = c.c_void_p()
        self.lib.nvmlErrorString.restype = c.c_char_p
        for fn in ("GetHandleByUUID", "GetNumFans", "GetTemperature",
                   "GetFanControlPolicy_v2", "SetFanSpeed_v2", "GetFanSpeed_v2",
                   "SetDefaultFanSpeed_v2"):
            getattr(self.lib, "nvmlDevice" + fn)
        self.check(self.lib.nvmlInit_v2(), "init")
        try:
            self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), c.byref(self.dev)), "GPU UUID")
            self.count = self.read("GetNumFans")
            if not 1 <= self.count <= 32:
                raise RuntimeError("No supported fans on this device")
        except BaseException:
            self.close()
            raise

    def check(self, code, op):
        if code:
            raise RuntimeError(f"{op}: NVML {code} {self.lib.nvmlErrorString(code)!r}")

    def call(self, op, *args):
        self.check(getattr(self.lib, "nvmlDevice" + op)(self.dev, *args), op)

    def read(self, op, *args):
        value = c.c_uint()
        self.call(op, *args, c.byref(value))
        return value.value

    def close(self):
        self.lib.nvmlShutdown()


class Control:
    def __init__(self, gpu):
        self.gpu = gpu
        self.owned = set()
        self.target = 0
        self.lower_after = self.report_at = 0
        self.low_since = None

    def restore(self):
        if not self.owned:
            return
        for attempt in range(3):
            for fan in list(self.owned):
                try:
                    self.gpu.call("SetDefaultFanSpeed_v2", fan)
                    if self.gpu.read("GetFanControlPolicy_v2", fan) == 0:
                        self.owned.remove(fan)
                except RuntimeError as err:
                    log(str(err))
            if not self.owned:
                self.target = 0
                self.low_since = None
                log("Fan restored to AUTO (verified)")
                return
            time.sleep(0.1)
        raise RuntimeError(f"AUTO reset failed for fans {sorted(self.owned)}. Check driver settings!")

    def tick(self, now):
        temp = self.gpu.read("GetTemperature", 0)
        if not 0 < temp < 150:
            raise RuntimeError("Invalid GPU temperature")
        if temp < 50:
            self.restore()
            return
        if not self.owned:
            for fan in range(self.gpu.count):
                if self.gpu.read("GetFanControlPolicy_v2", fan) != 0:
                    raise RuntimeError("Fan already in manual mode. Leaving existing policy alone.")
        requested = 100 if temp >= 74 else max(50, 50 + 2 * (temp - 55))
        if requested >= self.target:
            self.lower_after = now + 5
        elif now < self.lower_after:
            requested = self.target
        else:
            requested = max(requested, self.target - 5)
        changed = requested != self.target
        if changed:
            for fan in range(self.gpu.count):
                self.gpu.call("SetFanSpeed_v2", fan, requested)
                self.owned.add(fan)
            self.target = requested
            self.lower_after = now + 5
        speeds = [self.gpu.read("GetFanSpeed_v2", fan) for fan in range(self.gpu.count)]
        if changed or now >= self.report_at:
            log(f"GPU {temp} C | fan target {self.target}% | NVML reported {speeds}%")
            self.report_at = now + 5
        # Allow time to spin up. NVML reports percent, not physical tachometer RPM.
        if min(speeds) + 15 < self.target:
            if self.low_since is None:
                self.low_since = now
            elif now - self.low_since >= 5:
                raise RuntimeError("Reported fan speed remains below target")
        else:
            self.low_since = None


def owner_closed(fd):
    # Managed mode reserves stdin as a lifetime pipe. No commands are read.
    return bool(select.select([fd], [], [], 0)[0])


def supervise(conn, control, uid, stopping, clock=time.monotonic, owner=None):
    peer_pid, peer_uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if peer_uid != uid or (owner is not None and peer_pid != owner):
        return False
    conn.settimeout(POLL)
    deadline = clock() + LEASE
    next_tick = 0
    started = False
    try:
        while not stopping():
            try:
                packet = conn.recv(2)
            except socket.timeout:
                packet = None
            now = clock()
            if now >= deadline:
                log("Miner heartbeat expired")
                break
            if packet is not None:
                if packet != b"M":
                    break
                started = True
                deadline = now + LEASE
            if started and now >= next_tick:
                control.tick(now)
                next_tick = now + POLL
    finally:
        control.restore()
    return started


def main():
    managed = len(sys.argv) == 3 and re.fullmatch(r"[1-9][0-9]*", sys.argv[2])
    owner = int(sys.argv[2]) if managed else None
    if (len(sys.argv) != 2 and not managed) or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", sys.argv[1]):
        sys.exit("Usage: sudo /usr/bin/python3 -I -S mercahash-fan-helper.py GPU-<UUID>")
    if not sys.flags.isolated or not sys.flags.no_site or os.geteuid() != 0:
        sys.exit("Run only the helper with sudo /usr/bin/python3 -I -S")
    uid = int(os.environ.get("SUDO_UID", "0"))
    if uid <= 0:
        sys.exit("Start via sudo from the non-root account running ccminer")
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    def stopping():
        return stopped or (owner is not None and owner_closed(0))

    uuid = sys.argv[1].lower()
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind("\0ccminer.merca." + uuid)
        listener.settimeout(POLL)
        gpu = NVML(sys.argv[1])
        try:
            control = Control(gpu)
            listener.listen(1)
            log(f"Ready for uid {uid}, {uuid}, {gpu.count} fan(s). Waiting for ccminer.")
            idle = time.monotonic() + IDLE_EXIT
            while not stopping() and (owner is not None or time.monotonic() < idle):
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    if supervise(conn, control, uid, stopping, owner=owner):
                        idle = time.monotonic() + IDLE_EXIT
        finally:
            gpu.close()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, AttributeError) as exc:
        sys.exit(str(exc))
