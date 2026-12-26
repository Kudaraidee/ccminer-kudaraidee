"""No root, display or GPU required."""
import os
from pathlib import Path
import runpy
import socket
import unittest

helper = runpy.run_path(str(Path(__file__).resolve().parents[1] / "mercahash-fan-helper.py"))
Control = helper["Control"]
supervise = helper["supervise"]


class GPU:
    count = 2

    def __init__(self):
        self.temp = 75
        self.manual = {}
        self.fail = None
        self.slow = False
        self.resets = []

    def read(self, op, fan):
        if op == "GetTemperature":
            return self.temp
        if op == "GetFanControlPolicy_v2":
            return int(fan in self.manual)
        if op == "GetFanSpeed_v2":
            return 0 if self.slow else self.manual[fan]
        raise AssertionError(op)

    def call(self, op, fan, *args):
        if op == "SetDefaultFanSpeed_v2":
            self.resets.append(fan)
            self.manual.pop(fan)
        elif op == "SetFanSpeed_v2":
            if fan == self.fail:
                raise RuntimeError("set failed")
            self.manual[fan] = args[0]
        else:
            raise AssertionError(op)


class TestHelper(unittest.TestCase):
    def setUp(self):
        self.gpu = GPU()
        self.control = Control(self.gpu)
        self.a, self.b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(self.a.close)
        self.addCleanup(self.b.close)

    def serve(self, **kwargs):
        return supervise(self.b, self.control, os.getuid(), lambda: False, **kwargs)

    def test_managed_lifetime(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.assertFalse(helper["owner_closed"](reader))
        os.close(writer)
        self.assertTrue(helper["owner_closed"](reader))

    def test_managed_wrong_process(self):
        self.a.send(b"M")
        self.a.close()
        self.assertFalse(self.serve(owner=os.getpid() + 1))
        self.assertFalse(self.gpu.manual)

    def test_managed_shutdown(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        self.a.send(b"M")
        def stopped():
            if self.gpu.manual:
                os.close(writer)
            return helper["owner_closed"](reader)
        self.assertTrue(supervise(self.b, self.control, os.getuid(), stopped, owner=os.getpid()))
        self.assertCountEqual(self.gpu.resets, [0, 1])

    def test_cold_spinup(self):
        self.gpu.temp = 42
        self.control.tick(0)
        self.assertEqual(self.gpu.manual, {0: 100, 1: 100})
        self.control.tick(10)
        self.assertEqual(self.gpu.manual, {0: 100, 1: 100})
        self.control.restore()
        self.assertFalse(self.gpu.manual)

    def test_first_heartbeat_starts_fan(self):
        self.gpu.temp = 42
        self.a.send(b"M")
        self.a.close()
        self.assertTrue(self.serve())
        self.assertCountEqual(self.gpu.resets, [0, 1])

    def test_trial_after_spinup(self):
        # Keep the lease live for longer than the ten-second startup boost.
        self.gpu.temp = 60
        targets = []
        packets = [b"M"] * 5 + [b"T"] * 4 + [b"M"] * 3
        for packet in packets:
            self.a.send(packet)
        self.a.close()
        ticks = iter([0] + list(range(0, 26, 2)))
        def clock():
            targets.append(self.control.target)
            return next(ticks)
        self.assertTrue(self.serve(clock=clock))
        self.assertEqual(targets[7:11], [100] * 4)
        self.assertEqual(targets[-1], 100)
        self.assertFalse(self.gpu.manual)

    def test_trial_expiry(self):
        self.gpu.temp = 42
        self.a.send(b"T")
        self.assertTrue(self.serve(clock=iter([0, 0.1, 3.1]).__next__))
        self.assertCountEqual(self.gpu.resets, [0, 1])

    def test_full_speed_during_mining_and_cooling(self):
        for now, temp in enumerate([42, 55, 65, 73, 78, 79, 72, 60, 42]):
            self.gpu.temp = temp
            self.control.tick(now * 10)
            self.assertEqual(self.gpu.manual, {0: 100, 1: 100})
        self.control.restore()
        self.assertFalse(self.gpu.manual)

    def test_disconnect(self):
        self.a.send(b"M")
        self.a.close()
        self.assertTrue(self.serve())
        self.assertCountEqual(self.gpu.resets, [0, 1])

    def test_timeout(self):
        self.a.send(b"M")
        self.assertTrue(self.serve(clock=iter([0, 0.1, 3.1]).__next__))
        self.assertCountEqual(self.gpu.resets, [0, 1])

    def test_wrong_user(self):
        self.a.send(b"M")
        self.assertFalse(supervise(self.b, self.control, os.getuid() + 1, lambda: False))
        self.assertFalse(self.gpu.manual)

    def test_reject_payload(self):
        self.a.send(b"M=10")
        self.assertFalse(self.serve())
        self.assertFalse(self.gpu.manual)

    def test_manual(self):
        self.gpu.manual[1] = 85
        self.a.send(b"M")
        with self.assertRaisesRegex(RuntimeError, "manual"):
            self.serve()
        self.assertEqual(self.gpu.manual, {1: 85})

    def test_partial_write(self):
        self.gpu.fail = 1
        self.a.send(b"M")
        with self.assertRaisesRegex(RuntimeError, "set failed"):
            self.serve()
        self.assertEqual(self.gpu.resets, [0])

    def test_sensor_loss(self):
        self.control.tick(0)
        self.gpu.temp = 0
        self.a.send(b"M")
        with self.assertRaisesRegex(RuntimeError, "temperature"):
            self.serve()
        self.assertFalse(self.gpu.manual)

    def test_low_fan(self):
        self.gpu.slow = True
        self.control.tick(0)
        self.a.send(b"M")
        with self.assertRaisesRegex(RuntimeError, "below target"):
            self.serve(clock=lambda: 5.1)
        self.assertFalse(self.gpu.manual)

    def test_shutdown(self):
        self.a.send(b"M")
        self.assertTrue(supervise(self.b, self.control, os.getuid(), iter([False, True]).__next__))
        self.assertFalse(self.gpu.manual)


if __name__ == "__main__":
    unittest.main()
