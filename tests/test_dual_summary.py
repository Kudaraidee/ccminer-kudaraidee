"""Deterministic tests for tests/dual_summary.py summarize() CLI output.

Covers legacy compact lines, compact lines timed with
``[YYYY-MM-DD HH:MM:SS]`` (including a thermal gap), and new debug lines
with positive ``dt``, plus baseline skipping and invalid-``dt`` skipping.
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dual_summary


def summarized(text):
    """Write ``text`` to a temp log and return summarize()'s stdout."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / 'run.log'
        log.write_text(text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dual_summary.summarize(str(log))
        return buf.getvalue()


class DualSummaryTest(unittest.TestCase):
    def test_debug_baseline_then_later_idle(self):
        out = summarized(
            "[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 0.000\n"
            "[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1 | duty 100% batch 1024 dt 2.000\n"
            "[dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 1.000\n"
        )
        self.assertIn(
            '  3.0s  233.33 kH/s  6.00 MH/s  on target 0/2 windows  '
            '(2 precise dt, 0 approx from timestamps)', out)

    def test_ansi_prefix_debug_baseline(self):
        out = summarized(
            "\x1b[1;32m[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 0.000\x1b[0m\n"
            "\x1b[2m[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1 | duty 100% batch 1024 dt 2.000\x1b[0m\n"
            "\x1b[3m[dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 1.000\x1b[0m\n"
        )
        self.assertIn(
            '  3.0s  233.33 kH/s  6.00 MH/s  on target 0/2 windows  '
            '(2 precise dt, 0 approx from timestamps)', out)

    def test_ansi_timestamp_prefix(self):
        out = summarized(
            "\x1b[1m[2026-12-21 12:00:00] [dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 0.000\x1b[0m\n"
            "\x1b[2m[2026-12-21 12:00:05] [dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1 | duty 100% batch 1024 dt 2.000\x1b[0m\n"
            "\x1b[3m[2026-12-21 12:00:20] [dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 1.000\x1b[0m\n"
        )
        self.assertIn(
            '  3.0s  233.33 kH/s  6.00 MH/s  on target 0/2 windows  '
            '(2 precise dt, 0 approx from timestamps)', out)

    def test_legacy_verthash_no_total(self):
        out = summarized(
            "[dual] Verthash 200.00 kH/s A:1 R:1 | SHA3t 10.00 MH/s A:1 R:1\n"
            "[dual] Verthash 300.00 kH/s A:1 R:1 | SHA3t 8.00 MH/s A:1 R:1\n"
        )
        self.assertIn(
            '  10.0s  250.00 kH/s  9.00 MH/s  on target 1/2 windows  '
            '(0 precise dt, 2 approx from timestamps)', out)

    def test_gpu0_prefix(self):
        out = summarized(
            "[dual] GPU #0: Verthash 200.00 kH/s A:1 R:1 | SHA3t 10.00 MH/s A:1 R:1\n"
            "[dual] GPU #0: Verthash 300.00 kH/s A:1 R:1 | SHA3t 8.00 MH/s A:1 R:1\n"
        )
        self.assertIn(
            '  10.0s  250.00 kH/s  9.00 MH/s  on target 1/2 windows  '
            '(0 precise dt, 2 approx from timestamps)', out)

    def test_compact_baseline_then_later_idle(self):
        out = summarized(
            "[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1\n"
            "[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1\n"
            "[dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1\n"
        )
        self.assertIn(
            '  10.0s  250.00 kH/s  4.50 MH/s  on target 0/2 windows  '
            '(0 precise dt, 2 approx from timestamps)', out)

    def test_compact_timestamps_thermal_gap(self):
        out = summarized(
            "[2026-12-21 12:00:00] [dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1\n"
            "[2026-12-21 12:00:05] [dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 10.00 MH/s A:1 R:1\n"
            "[2026-12-21 12:00:20] [dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 8.00 MH/s A:1 R:1\n"
        )
        self.assertIn(
            '  20.0s  275.00 kH/s  8.50 MH/s  on target 1/2 windows  '
            '(0 precise dt, 2 approx from timestamps)', out)

    def test_compact_first_and_untimed_fallback(self):
        out = summarized(
            "[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 10.00 MH/s A:1 R:1\n"
            "[2026-12-21 12:00:10] [dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 8.00 MH/s A:1 R:1\n"
            "[2026-12-21 12:00:13] [dual] Total: Verthash 400.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1\n"
        )
        self.assertIn(
            '  13.0s  284.62 kH/s  9.00 MH/s  on target 2/3 windows  '
            '(0 precise dt, 3 approx from timestamps)', out)

    def test_debug_invalid_dt_skipped(self):
        out = summarized(
            "[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1 | duty 50% batch 1024 dt 0.000\n"
            "[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1 | duty 100% batch 2048 dt 4.000\n"
        )
        self.assertIn(
            '  4.0s  200.00 kH/s  9.00 MH/s  on target 0/1 windows  '
            '(1 precise dt, 0 approx from timestamps)', out)

    def test_mixed_compact_and_debug(self):
        out = summarized(
            "[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1\n"
            "[dual] Total: Verthash 200.00 kH/s A:1 R:1 | SHA3t 9.00 MH/s A:1 R:1\n"
            "[2026-12-21 12:00:00] [dual] Total: Verthash 300.00 kH/s A:1 R:1 | SHA3t 8.00 MH/s A:1 R:1 | duty 100% batch 1024 dt 6.000\n"
        )
        self.assertIn(
            '  11.0s  254.55 kH/s  8.45 MH/s  on target 1/2 windows  '
            '(1 precise dt, 1 approx from timestamps)', out)

    def test_all_baseline_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text(
                "[dual] Total: Verthash 100.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1 | duty 0% batch 0 dt 0.000\n"
                "[dual] Total: Verthash 101.00 kH/s A:1 R:1 | SHA3t 0.00 MH/s A:0 R:1\n"
            )
            with self.assertRaises(ValueError):
                dual_summary.summarize(str(log))

    def test_empty_log_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text("no dual lines here\n")
            with self.assertRaises(ValueError):
                dual_summary.summarize(str(log))


if __name__ == '__main__':
    unittest.main()
