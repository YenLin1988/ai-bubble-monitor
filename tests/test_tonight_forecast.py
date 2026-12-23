import contextlib
import datetime as dt
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_tonight_study as study  # noqa: E402
import tonight_forecast as tf  # noqa: E402


class ForecastTests(unittest.TestCase):
    def test_model_learns_a_real_link_and_only_from_the_past(self):
        idx = pd.bdate_range("2024-01-01", periods=400)
        x = pd.DataFrame({"a": np.random.default_rng(0).normal(size=400)}, index=idx)
        out = study.walk_forward(x, x["a"] * 0.01, "M", 120)
        self.assertGreater(study.edge(out["p"], x["a"].reindex(out.index))[0], 0.95)
        changed = x["a"] * 0.01
        changed.iloc[300:] = 9.0  # rewriting the future must not move earlier forecasts
        early = out.index[out.index < idx[300].replace(day=1)]
        pd.testing.assert_series_equal(study.walk_forward(x, changed, "M", 120)["p"][early], out["p"][early])

    def test_overnight_move_uses_only_bars_before_the_open(self):
        hours = pd.date_range("2026-12-17", "2026-12-22 23:00", freq="h", tz="America/New_York")
        h = pd.DataFrame(100.0, index=hours, columns=list(study.OVERNIGHT))
        h.loc["2026-12-21 08:00"] = 102.0       # Monday, bar ending 09:00
        h.loc["2026-12-21 09:00":"2026-12-21 14:00"] = 50.0  # after the open: must be ignored
        sessions = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-21"])
        self.assertAlmostEqual(study.futures_overnight(h, sessions).loc["2026-12-21", "fut_ES=F"], 0.02)

    def test_missing_daily_close_comes_from_the_last_hourly_bar(self):
        days = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
        df = pd.DataFrame({("Open", "SPY"): [99.0, np.nan], ("Close", "SPY"): [100.0, np.nan]}, index=days)
        hours = pd.DatetimeIndex(["2026-12-21 15:30", "2026-12-22 15:30", "2026-12-23 10:30"], tz="America/New_York")
        out = study.fill_missing_closes(df, pd.DataFrame({"SPY": [77.0, 101.0, 55.0]}, index=hours), days[-1])
        self.assertEqual(out[("Close", "SPY")].tolist(), [100.0, 101.0])  # posted closes and open sessions untouched

    def test_a_ticker_lost_in_the_download_is_fetched_again(self):
        days = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
        calls = []

        def fake(tickers, **kwargs):
            calls.append(tickers)
            lost = len(tickers) > 1
            return pd.DataFrame({("Close", t): [np.nan if lost and t == "NG=F" else 1.0] * 2 for t in tickers}, index=days)

        with mock.patch("yfinance.download", fake), mock.patch("builtins.print"):
            out = study.download(["ES=F", "NG=F"])
        self.assertEqual(calls, [["ES=F", "NG=F"], ["NG=F"]])
        self.assertTrue(out["Close"][["ES=F", "NG=F"]].notna().all().all())

    def test_rsi_reads_the_watchlist_without_printing_it(self):
        days = pd.bdate_range("2026-11-02", "2026-12-22")
        up = pd.Series(np.arange(len(days)) + 100.0, index=days)

        def fake(tickers, **kwargs):
            print(tickers)
            if "interval" in kwargs:
                return pd.DataFrame({("Close", t): [1.0] for t in tickers}, index=pd.DatetimeIndex(["2026-12-22 15:30"], tz="UTC"))
            return pd.DataFrame({("Close", t): up if t != "AAA" else -up + 300 for t in tickers})

        out = io.StringIO()
        with mock.patch.object(study, "download", fake), contextlib.redirect_stdout(out):
            text = tf.rsi_text("aaa, BBB", pd.Timestamp("2026-12-22"))
        self.assertIn("AAA：0（超賣）", text)
        self.assertIn("BBB：100（超買）", text)
        self.assertEqual(out.getvalue(), "")
        with mock.patch.object(study, "download", side_effect=OSError("AAA")):
            self.assertNotIn("AAA", tf.rsi_text("AAA", pd.Timestamp("2026-12-22")))

    def test_early_close_uses_the_last_bar_before_it(self):
        hours = pd.date_range("2026-12-24", "2026-12-24 12:00", freq="h", tz="America/New_York")
        h = pd.DataFrame(100.0, index=hours, columns=list(study.OVERNIGHT))
        h.iloc[-1] = 103.0
        self.assertEqual(study.at_close(h).loc["2026-12-24", "ES=F"], 103.0)

    def _files(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, file in (("LOG_PATH", "t.csv"), ("AGENT_PATH", "a.csv")):
            patch = mock.patch.object(tf, name, Path(tmp.name) / file)
            patch.start()
            self.addCleanup(patch.stop)
        rows = [["2026-12-21", "SPY", 0.004, True], ["2026-12-21", "SMH", 0.002, False], ["2026-12-22", "SPY", 0.001, False]]
        pd.DataFrame([[*r, True, np.nan, "2026-12-21 13:45 UTC"] for r in rows], columns=tf.COLUMNS).to_csv(tf.LOG_PATH, index=False)
        cl = pd.DataFrame(100.0, index=pd.DatetimeIndex(["2026-12-18", "2026-12-21"]), columns=list(study.SECTORS))
        cl.loc["2026-12-21", "SPY"], cl.loc["2026-12-21", "SMH"] = 101.0, 97.0
        return cl

    def test_grading_scores_model_and_agent_separately(self):
        cl = self._files()
        with mock.patch("builtins.print"):
            tf.record_agent("SMH=down", "2026-12-21", dt.datetime.now(dt.timezone.utc))
        with self.assertRaises(SystemExit):
            tf.record_agent("SMH=flat", "2026-12-21", dt.datetime.now(dt.timezone.utc))
        done = tf.scores(tf.fill_actual(tf.read_log(tf.LOG_PATH, tf.COLUMNS), cl), tf.read_log(tf.AGENT_PATH, tf.AGENT_COLUMNS))
        self.assertEqual(done["model_right"].tolist(), [True, False])  # the unfinished session is left out
        self.assertEqual(done["agent_right"].dropna().tolist(), [True])
        self.assertIn("模型 50%", tf.grade_text(done))

    def test_grade_is_sent_once_and_again_after_a_failure(self):
        cl = self._files()

        class Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return dt.datetime(2026, 12, 21, 23, 0, tzinfo=dt.timezone.utc).astimezone(tz)

        def run(status):
            sent = []
            fake = lambda alerts: sent.extend(alerts) or [{"channel": "email", "status": status}]  # noqa: E731
            clock = SimpleNamespace(datetime=Clock, timezone=dt.timezone, time=dt.time, date=dt.date)
            with mock.patch.object(tf, "dt", clock), mock.patch.object(tf, "dispatch_alerts", fake), \
                    mock.patch.object(study, "daily", lambda fresh: (cl, cl)), \
                    mock.patch.object(sys, "argv", ["x", "--grade", "--send"]), mock.patch.object(sys, "stdout", mock.MagicMock()):
                try:
                    tf.main()
                except SystemExit:
                    pass
            return len(sent)

        self.assertEqual([run("error: down"), run("sent"), run("sent")], [1, 1, 0])

    def test_only_a_forecast_near_the_open_is_final(self):
        log = pd.DataFrame({"session": ["2026-12-22"], "made_at": ["2026-12-22 06:47 UTC"]})
        self.assertFalse(tf.is_final(log, dt.date(2026, 12, 22)))
        log["made_at"] = "2026-12-22 13:45 UTC"
        self.assertTrue(tf.is_final(log, dt.date(2026, 12, 22)))


if __name__ == "__main__":
    unittest.main()
