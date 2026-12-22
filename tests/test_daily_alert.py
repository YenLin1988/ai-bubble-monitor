import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_due  # noqa: E402
import daily_alert as da  # noqa: E402
from bubble_monitor import health, signal_log  # noqa: E402
from bubble_monitor import market_calendar as mc  # noqa: E402

UTC = dt.timezone.utc


class CalendarTests(unittest.TestCase):
    def test_known_nyse_holidays(self):
        for day in ["2024-03-29", "2025-04-18", "2026-04-03", "2026-06-19", "2026-07-03", "2026-11-26",
                    "2026-12-25", "2027-01-01", "2027-05-31", "2023-01-02", "2022-12-26"]:
            self.assertFalse(mc.is_trading_day(dt.date.fromisoformat(day)), day)
        for day in ["2021-12-31", "2026-12-24", "2026-12-31", "2026-10-12", "2026-11-11", "2021-06-18"]:
            self.assertTrue(mc.is_trading_day(dt.date.fromisoformat(day)), day)

    def test_last_closed_session(self):
        def last(*args):
            return mc.last_closed_session(dt.datetime(*args, tzinfo=UTC)).isoformat()

        self.assertEqual(last(2026, 12, 15, 15, 54), "2026-12-14")  # mid-session: yesterday's close
        self.assertEqual(last(2026, 12, 15, 21, 30), "2026-12-14")  # just closed, not final yet
        self.assertEqual(last(2026, 12, 15, 22, 0), "2026-12-15")
        self.assertEqual(last(2026, 7, 15, 21, 0), "2026-07-15")    # summer time
        self.assertEqual(last(2026, 12, 26, 3, 0), "2026-12-24")    # Christmas

    def test_week_and_month_ends_skip_holidays(self):
        self.assertTrue(mc.is_last_session_of_week(dt.date(2026, 12, 24)))  # Friday is Christmas
        self.assertFalse(mc.is_last_session_of_week(dt.date(2026, 12, 17)))
        self.assertTrue(mc.is_last_session_of_month(dt.date(2027, 5, 28)))  # Monday 31st is Memorial Day
        self.assertTrue(mc.is_last_session_of_month(dt.date(2026, 12, 31)))


class RunTests(unittest.TestCase):
    """main() end to end on synthetic prices that crash in the last week of December."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.idx = pd.DatetimeIndex([d for d in pd.bdate_range("2024-01-02", "2027-01-08") if mc.is_trading_day(d.date())])
        price = pd.Series(np.linspace(100, 200, len(self.idx)), index=self.idx)
        price.loc["2026-12-28":] = 80.0
        self.price, self.sent, self.status, self.down = price, [], "sent", set()
        self.available = None  # last bar Yahoo serves; None = everything up to the (possibly open) session

    def run_at(self, *when, args=()):
        now = dt.datetime(*when, tzinfo=UTC)

        class Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return now

        def yahoo(ticker):
            if ticker in self.down:
                raise ConnectionError("down")
            flat = {"^VIX": 15.0, "^VIX3M": 18.0}.get(ticker)
            s = self.price if flat is None else self.price * 0 + flat
            return s.loc[: self.available or pd.Timestamp(now.date())]

        def send(alerts):
            self.sent += [a.title for a in alerts]
            return [{"channel": "email", "status": self.status}] if alerts else []

        fred = pd.Series(1.0, index=pd.bdate_range("2024-01-02", now.date()))
        with mock.patch.object(da, "dt", SimpleNamespace(datetime=Clock, timezone=dt.timezone)), mock.patch.object(health, "load_yahoo", yahoo), \
                mock.patch.object(health, "load_fred", lambda sid: fred), \
                mock.patch.object(da, "dispatch_alerts", send), mock.patch.object(da, "load_dotenv", lambda p: None), \
                mock.patch.object(da, "CACHE_DIR", None), mock.patch.object(da, "LOG_PATH", self.data / "signal_log.csv"), \
                mock.patch.object(da, "PENDING_PATH", self.data / "pending_retry.json"), \
                mock.patch.dict("os.environ", {"ALERT_INDEX": "sox", "ALERT_MIN_WARNING_LEVEL": "3"}), \
                mock.patch.object(sys, "argv", ["daily_alert.py", *args]), \
                mock.patch.object(sys, "stdout", mock.MagicMock()):
            da.main()

    def dates(self):
        return signal_log.read_log(self.data / "signal_log.csv")["date"].tolist()

    def exits(self):
        return [t for t in self.sent if "出場訊號：" in t]

    def test_skipped_month_end_is_caught_up_once(self):
        self.run_at(2026, 12, 30, 23, 0)
        self.assertEqual(self.dates(), ["2026-12-30"])
        self.assertEqual(self.exits(), [])
        self.run_at(2027, 1, 5, 1, 0)  # nothing ran after the 12/31 close
        self.assertEqual(self.dates(), ["2026-12-30", "2026-12-31", "2027-01-04"])
        self.assertEqual(len(self.exits()), 1)
        self.assertIn("補發 12/31", self.exits()[0])
        n = len(self.sent)
        self.run_at(2027, 1, 5, 2, 0)  # same session again: nothing is sent twice
        self.assertEqual(len(self.sent), n)

    def test_open_session_is_not_logged(self):
        self.run_at(2026, 12, 29, 23, 0)
        self.run_at(2026, 12, 30, 16, 0)
        self.assertEqual(self.dates(), ["2026-12-29"])

    def test_late_prices_are_processed_when_they_arrive(self):
        self.run_at(2026, 12, 30, 23, 0)
        self.available = "2026-12-30"
        self.run_at(2026, 12, 31, 23, 0)
        self.assertEqual(self.dates(), ["2026-12-30"])
        self.assertTrue(check_due.check_due(self.data, "sox", dt.datetime(2027, 1, 1, 0, 30, tzinfo=UTC)))
        self.available = None
        self.run_at(2027, 1, 1, 0, 30, args=["--retry"])
        self.assertEqual(len(self.exits()), 1)
        self.assertNotIn("補發", self.exits()[0])
        self.assertFalse(check_due.check_due(self.data, "sox", dt.datetime(2027, 1, 1, 2, 30, tzinfo=UTC)))

    def test_failed_email_is_sent_again(self):
        self.run_at(2026, 12, 30, 23, 0)
        self.status = "error: smtp down"
        with self.assertRaises(SystemExit):
            self.run_at(2026, 12, 31, 23, 0)
        self.assertEqual(self.dates(), ["2026-12-30"])
        self.status = "sent"
        self.run_at(2027, 1, 1, 0, 30, args=["--retry"])
        self.assertEqual(len(self.exits()), 2)
        self.assertEqual(self.dates(), ["2026-12-30", "2026-12-31"])

    def test_weekly_summary_follows_the_last_session_of_the_week(self):
        self.run_at(2026, 12, 16, 23, 0)
        self.run_at(2026, 12, 18, 1, 0)   # Friday in UTC, but Thursday's session
        self.assertFalse(any("本週摘要" in t for t in self.sent))
        self.run_at(2026, 12, 19, 1, 0)   # Friday's session, already Saturday in UTC
        self.assertEqual(sum("本週摘要" in t for t in self.sent), 1)

    def test_outage_then_one_recovery_report(self):
        self.run_at(2026, 12, 15, 23, 0)
        self.down = {"^RUT"}
        self.run_at(2026, 12, 16, 23, 0)
        self.assertEqual(self.dates()[-1], "2026-12-16")  # an optional series does not stop the check
        self.assertTrue((self.data / "pending_retry.json").exists())
        n = len(self.sent)
        self.run_at(2026, 12, 17, 1, 0, args=["--retry"])
        self.assertEqual(len(self.sent), n)  # still down: silent
        self.down = set()
        self.run_at(2026, 12, 17, 3, 0, args=["--retry"])
        self.assertEqual([t for t in self.sent[n:] if "資料已恢復" in t], self.sent[n:])
        self.assertEqual(len(self.sent), n + 1)
        self.assertFalse((self.data / "pending_retry.json").exists())


if __name__ == "__main__":
    unittest.main()
