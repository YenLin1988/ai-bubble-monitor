"""Do insider purchases make bottom (or top) calls better? Needs scripts/fetch_insider_data.py first.

Rules fixed before looking at any result:
  Measure   companies with insider open-market purchases / companies with purchases or sales, summed over 21
            trading days, as a percentile of the past 3 years. Dated by filing, used from the next trading day.
  Bottom    among days at least 10% below the 1-year high: is the 126-day return higher when the percentile is
            >= 90 than on the other such days?
  Top       among days within 10% of the high: is the worst fall in the next 126 days deeper when it is <= 10?
  Pass      right direction in both 2009-2016 and 2017-2026, and p < 0.05 against 2,000 random circular shifts of
            the measure (shifts keep its persistence, so overlapping days are not counted as independent).
            Must hold on the S&P 500 and on SOX.

Usage: python scripts/run_insider_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bubble_monitor.data_sources import cached, load_yahoo  # noqa: E402

CACHE = ROOT / "data" / "backtest_cache"
INDEXES = {"spx": "^GSPC", "ndx": "^NDX", "sox": "^SOX"}
WINDOW, LOOKBACK, HORIZON, SHIFTS = 21, 756, 126, 2000
SPLIT = "2017-01-01"


def insider_percentile(daily: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Trailing percentile of the purchase share, known at the start of each trading day."""
    d = daily.groupby("date")[["buy_issuers", "sell_issuers"]].sum()
    # Filings dated on a non-trading day count on the next trading day.
    slot = days.searchsorted(d.index)
    d = d[slot < len(days)].groupby(days[slot[slot < len(days)]]).sum().reindex(days)
    d = d.loc[d.first_valid_index(): d.last_valid_index()].fillna(0).rolling(WINDOW).sum()
    share = d["buy_issuers"] / (d["buy_issuers"] + d["sell_issuers"])
    return share.rolling(LOOKBACK, min_periods=LOOKBACK).rank(pct=True).shift(1).reindex(days)


def test(pct: pd.Series, flag, outcome: pd.Series, universe: pd.Series, sign: int) -> dict:
    data = pd.DataFrame({"pct": pct, "out": outcome, "in": universe}).dropna(subset=["pct"])
    use = (data["in"].astype(bool) & data["out"].notna()).values
    out, on = data["out"].values, flag(data["pct"]).values
    first = np.asarray(data.index < SPLIT)

    def gap(mark, part=True):
        a, b = out[use & mark & part], out[use & ~mark & part]
        return a.mean() - b.mean() if len(a) and len(b) else np.nan

    rng = np.random.default_rng(0)
    real = gap(on) * sign
    fake = np.array([gap(np.roll(on, k)) * sign for k in rng.integers(WINDOW, len(on) - WINDOW, SHIFTS)])
    return {"days": int((use & on).sum()), "with": out[use & on].mean(), "without": out[use & ~on].mean(),
            "half1": gap(on, first), "half2": gap(on, ~first), "p": float(np.nanmean(fake >= real))}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    daily = pd.read_csv(CACHE / "insider_daily.csv", parse_dates=["date"])
    print(f"insider filings {daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}, {daily['quarter'].nunique()} quarters")
    for key, ticker in INDEXES.items():
        px = cached(CACHE, key, lambda t=ticker: load_yahoo(t)).loc["2005":]
        pct = insider_percentile(daily, px.index)
        dd = px / px.rolling(252, min_periods=20).max() - 1
        ahead = px[::-1].rolling(HORIZON + 1, min_periods=HORIZON + 1).min()[::-1]
        ret, worst = px.shift(-HORIZON) / px - 1, ahead / px - 1
        for name, args in {"bottom: 126-day return, share >= 90th pct": (lambda s: s >= 0.9, ret, dd <= -0.10, 1),
                           "top: worst 126-day fall, share <= 10th pct": (lambda s: s <= 0.1, worst, dd > -0.10, -1)}.items():
            r, sign = test(pct, *args), args[-1]
            ok = r["half1"] * sign > 0 and r["half2"] * sign > 0 and r["p"] < 0.05
            print(f"{key} {name}: {r['days']} days {r['with']:+.1%} vs {r['without']:+.1%} | gap {r['half1']:+.1%} / "
                  f"{r['half2']:+.1%} | p={r['p']:.3f} {'PASS' if ok else 'fail'}")
        if key != "ndx":
            heavy = (pct >= 0.9) & (dd <= -0.10)
            starts = heavy[heavy & ~heavy.shift(1, fill_value=False).rolling(60, min_periods=1).max().astype(bool)].index
            print("  bottom episodes: " + ", ".join(f"{d:%Y-%m-%d} ({ret[d]:+.0%})" for d in starts))


if __name__ == "__main__":
    main()
