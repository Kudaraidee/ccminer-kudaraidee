"""Summarize simultaneous, non-overlapping dual windows, excluding startup.

Each log line is parsed independently. ANSI color codes are stripped first,
the timestamp (if any) is matched separately at the start of the line as
``[YYYY-MM-DD HH:MM:SS]``, and the rates are then searched for after a
``[dual]`` marker (``GPU #0:``, ``Total:``, or legacy ``Verthash``).
Debug lines carry an optional ``dt``; windows with missing or non-positive
``dt`` are dropped. Compact (no ``batch``/``dt``) lines derive the interval
from successive timestamps, falling back to five seconds.

Leading baseline windows -- debug ``batch 0`` or compact ``SHA3t 0.00`` --
are skipped until the first positive paired window; idle periods later in
the log are kept.
"""
import re
import sys
from datetime import datetime
from pathlib import Path

# ANSI escape / color sequences stripped from each line before parsing.
ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')

# Timestamp matched separately at the start of a line.
TS_RE = re.compile(r'^\s*\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*')

# Dual marker, present in every supported layout:
#   [dual] GPU #0: Verthash N.NN kH/s ... SHA3t N.NN MH/s ...
#   [dual] Total: Verthash N.NN kH/s ... SHA3t N.NN MH/s ...
#   [dual] Verthash N.NN kH/s ... SHA3t N.NN MH/s ...   (legacy)
DUAL_RE = re.compile(r'\[dual\]')
RATE_RE = re.compile(
    r'Verthash\s*([\d.]+)\s*kH/s.*?SHA3t\s*([\d.]+)\s*MH/s'
)
BATCH_RE = re.compile(r'\bbatch\s*(\d+)')
DT_RE = re.compile(r'\bdt\s*([\d.]+)')

DEFAULT_WINDOW_SECONDS = 5.0
TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M:%S'


def _parse_timestamp(value):
    if value is None:
        return None
    return datetime.strptime(value, TIMESTAMP_FORMAT)


def summarize(path):
    """Print a duration-weighted summary of the dual samples in ``path``."""
    text = Path(path).read_text()
    rows = []  # (verthash, sha3t, interval_seconds, precise_dt)
    last_ts = None
    started = False  # first positive paired window seen yet?

    for raw_line in text.splitlines():
        line = ANSI_RE.sub('', raw_line)
        if not DUAL_RE.search(line):
            continue

        ts_match = TS_RE.match(line)
        current_ts = _parse_timestamp(ts_match.group(1) if ts_match else None)

        rate_match = RATE_RE.search(line)
        if rate_match is None:
            continue
        verthash = float(rate_match.group(1))
        sha3t = float(rate_match.group(2))

        batch_match = BATCH_RE.search(line)
        dt_match = DT_RE.search(line)
        is_debug = batch_match is not None
        baseline = (
            (is_debug and int(batch_match.group(1)) == 0)
            or ((not is_debug) and sha3t == 0.0)
        )

        # Skip leading baseline until the first positive paired window.
        if not started:
            if baseline:
                if current_ts is not None:
                    last_ts = current_ts
                continue
            started = True

        if is_debug:
            dt_text = dt_match.group(1) if dt_match else None
            try:
                interval = float(dt_text)
            except (TypeError, ValueError):
                if current_ts is not None:
                    last_ts = current_ts
                continue  # missing or invalid dt
            if interval <= 0.0:
                if current_ts is not None:
                    last_ts = current_ts
                continue  # skip invalid dt, including negative
            precise = True
        else:
            if current_ts is not None and last_ts is not None:
                interval = (current_ts - last_ts).total_seconds()
            else:
                interval = DEFAULT_WINDOW_SECONDS  # first or untimed window
            precise = False

        if current_ts is not None:
            last_ts = current_ts
        if interval > 0.0:
            rows.append((verthash, sha3t, interval, precise))

    if not rows:
        raise ValueError(f'{path}: no paired samples')
    elapsed = sum(t for _, _, t, _ in rows)
    vh = sum(row[0] * row[2] for row in rows) / elapsed
    sha = sum(row[1] * row[2] for row in rows) / elapsed
    hits = sum(v >= 206 and 8 <= s <= 10 for v, s, _, _ in rows)
    precise = sum(1 for _, _, _, p in rows if p)
    approx = len(rows) - precise
    print(f'{path}  {elapsed:.1f}s  {vh:.2f} kH/s  {sha:.2f} MH/s  '
          f'on target {hits}/{len(rows)} windows  '
          f'({precise} precise dt, {approx} approx from timestamps)')


if __name__ == '__main__':
    for name in sys.argv[1:]:
        summarize(name)
