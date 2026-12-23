import sys
import tempfile
import unittest
from pathlib import Path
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
        out = study.fill_missing_closes(df, pd.DataFrame({"SPY": [77.0, 101.0, 55.0]}, index=hours))
        self.assertEqual(out[("Close", "SPY")].tolist(), [100.0, 101.0])  # posted closes and open sessions untouched

    def test_grading_scores_model_and_agent_separately(self):
        idx = pd.DatetimeIndex(["2026-12-18", "2026-12-21"])
        cl = pd.DataFrame(100.0, index=idx, columns=list(study.SECTORS))
        cl.loc["2026-12-21", "SPY"], cl.loc["2026-12-21", "SMH"] = 101.0, 97.0
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tf, "LOG_PATH", Path(tmp) / "t.csv"), \
                mock.patch("builtins.print"):
            pd.DataFrame([["2026-12-21", "SPY", 0.004, True, True, "", "x"],
                          ["2026-12-21", "SMH", 0.002, False, True, "", "x"],
                          ["2026-12-22", "SPY", 0.001, False, True, "", "x"]],
                         columns=tf.COLUMNS).to_csv(tf.LOG_PATH, index=False)
            tf.record_agent("SMH=down", "2026-12-21")
            with self.assertRaises(SystemExit):
                tf.record_agent("SMH=down", "2026-12-23")  # no forecast for that session
            done = tf.scores(tf.read_log(), cl)
        self.assertEqual(done["model_right"].tolist(), [True, False])  # the unfinished session is left out
        self.assertEqual(done["agent_right"].dropna().tolist(), [True])
        self.assertIn("模型 50%", tf.grade_text(done))


if __name__ == "__main__":
    unittest.main()
