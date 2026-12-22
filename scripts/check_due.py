"""Workflow gate: is there anything for daily_alert.py to do? Standard library only.

Prints "true" while a retry marker exists or the last finished US session is not in the
forward-test log yet, otherwise "false". Lets the frequent scheduled runs stop early, and
lets any of them do the daily check when GitHub delays or drops the main one.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bubble_monitor.market_calendar import last_closed_session  # noqa: E402


def check_due(data_dir: Path, index_key: str, now: dt.datetime) -> bool:
    if (data_dir / "pending_retry.json").exists():
        return True
    log = data_dir / "signal_log.csv"
    if not log.exists():
        return True
    with log.open(encoding="utf-8", newline="") as f:
        logged = max((r["date"] for r in csv.DictReader(f) if r["index"] == index_key), default="")
    return logged < last_closed_session(now).isoformat()


if __name__ == "__main__":
    key = (os.environ.get("ALERT_INDEX") or "sox").lower().lstrip("^")
    print("true" if check_due(ROOT / "data", key, dt.datetime.now(dt.timezone.utc)) else "false")
