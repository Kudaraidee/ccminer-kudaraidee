import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dual
import dual_summary


class DualTest(unittest.TestCase):
    def test_tuning(self):
        self.assertEqual(dual.tune(50, 93, 100), 45)
        self.assertEqual(dual.tune(50, 96, 100), 50)
        self.assertEqual(dual.tune(50, 99, 100), 55)
        self.assertEqual(dual.tune(5, 10, 100), 5)
        self.assertEqual(dual.tune(100, 100, 100), 100)

    def test_pools_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / 'fake'
            fake.write_text("""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
a = sys.argv[1:]
if a[1] == 'verthash':
    assert a == '-a verthash -o pool1 -u wallet1 -p pw1 -i 16 -d 0,1'.split()
    Path('pid').write_text(str(os.getpid()))
    for i in range(3):
        print('CCMINER_VH_RATE 100', flush=True)
    time.sleep(8)
else:
    assert a == '-a sha3t -o pool2 -u wallet2 -p pw2 -i 20 -d 0,1 -b 0'.split()
    assert os.pread(int(os.environ['CCMINER_SHA3T_DUTY_FD']), 1, 0) == bytes([50])
    sys.exit(7)
""")
            fake.chmod(0o700)
            args = '-a verthash -o pool1 -u wallet1 -p pw1 -i 16 -d 0,1 --dual-algo sha3t --dual-url pool2 --dual-user wallet2 --dual-pass pw2 --dual-intensity 20 --auto-tune'
            result = subprocess.run([sys.executable, ROOT / 'dual.py', fake, *args.split()],
                                    cwd=tmp, timeout=10, capture_output=True)
            self.assertEqual(result.returncode, 7, result)
            with self.assertRaises(ProcessLookupError):
                os.kill(int((Path(tmp) / 'pid').read_text()), 0)


class DualSummaryTest(unittest.TestCase):
    def test_new_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text(
                "[dual] Total: Verthash 209.33 kH/s A:1 R:1 | SHA3t 8.58 MH/s A:2 R:1 | duty 100% batch 2048 dt 5.123\n"
                "[dual] Total: Verthash 210.00 kH/s A:2 R:1 | SHA3t 8.61 MH/s A:3 R:1 | duty 65% batch 1024 dt 4.987\n"
                "[dual] Total: Verthash 208.50 kH/s A:3 R:1 | SHA3t 8.55 MH/s A:4 R:1 | duty 100% batch 2048 dt 5.011\n"
            )
            self.assertEqual(dual_summary.summarize(str(log)), None)

    def test_old_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text(
                "[dual] Total: Verthash 209.33 kH/s A:1 R:1 | SHA3t 8.58 MH/s A:2 R:1\n"
                "[dual] Total: Verthash 210.00 kH/s A:2 R:1 | SHA3t 8.61 MH/s A:3 R:1\n"
                "[dual] Total: Verthash 208.50 kH/s A:3 R:1 | SHA3t 8.55 MH/s A:4 R:1\n"
            )
            self.assertEqual(dual_summary.summarize(str(log)), None)

    def test_mixed_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text(
                "[dual] Total: Verthash 209.33 kH/s A:1 R:1 | SHA3t 8.58 MH/s A:2 R:1\n"
                "[dual] Total: Verthash 210.00 kH/s A:2 R:1 | SHA3t 8.61 MH/s A:3 R:1 | duty 65% batch 1024 dt 4.987\n"
            )
            self.assertEqual(dual_summary.summarize(str(log)), None)

    def test_empty_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text("no dual lines here\n")
            with self.assertRaises(ValueError):
                dual_summary.summarize(str(log))


if __name__ == '__main__':
    unittest.main()
