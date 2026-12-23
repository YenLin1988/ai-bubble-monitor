"""Can tonight's US session be predicted, sector by sector, from what is known before the open?

Rules fixed before looking at any result:
  Inputs   only values final before 09:30 New York.
           long test  (2007+): same-day closes of Tokyo, Seoul, Taipei, Hong Kong; yesterday's moves of US
           sectors, VIX and its term structure, credit, yields, oil, gold, copper, gas, dollar and yen.
           short test (~2 years of hourly data): the above plus the move from yesterday's 16:00 to 09:00 New York
           of index, commodity and bond futures, currencies and crypto.
           European daily closes are not used: they are set after the US open.
  Targets  full     yesterday's close -> tonight's close (includes the opening gap)
           session  tonight's open -> tonight's close (what someone acting at the open can still get)
  Model    ridge regression per sector, refitted walk-forward (yearly in the long test, monthly in the short one)
           on past data only.
  Pass     direction accuracy at least 2 points above always guessing the more common direction,
           in both halves of the test period.
  Strong   the same accuracy on the fifth of days with the largest forecasts (cut-off from past data).
  Factors  every overnight factor x sector pair, rank correlation in both halves. A pair counts only if its
           sign agrees in both halves and it survives a Bonferroni correction over all pairs tested.
  Big days a full-session move of at least 2 daily standard deviations (past 250 days).
           AUC for "a big day, either way" and, among big days only, for "up rather than down".

Usage: python scripts/run_tonight_study.py [long|short]
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bubble_monitor.market_calendar import last_closed_session  # noqa: E402

CACHE = ROOT / "data" / "backtest_cache"
SECTORS = {"SPY": "S&P 500", "QQQ": "那斯達克 100", "SMH": "半導體", "XLK": "科技", "XLC": "通訊", "XLY": "非必需消費",
           "XLP": "必需消費", "XLF": "金融", "XLV": "醫療", "XLI": "工業", "XLE": "能源", "XLB": "原物料",
           "XLU": "公用事業", "XLRE": "房地產", "IWM": "小型股"}
ASIA = ["^N225", "^KS11", "^TWII", "^HSI"]
MACRO = {"CL=F": "油", "GC=F": "黃金", "HG=F": "銅", "NG=F": "天然氣", "DX-Y.NYB": "美元", "JPY=X": "日圓",
         "^TNX": "10年利率", "HYG": "高收益債", "TLT": "長債"}
OVERNIGHT = {"ES=F": "標普期貨", "NQ=F": "那指期貨", "RTY=F": "小型股期貨", "CL=F": "油", "NG=F": "天然氣",
             "GC=F": "黃金", "SI=F": "白銀", "HG=F": "銅", "ZN=F": "10年債期貨", "JPY=X": "日圓", "EURUSD=X": "歐元",
             "KRW=X": "韓元", "BTC-USD": "比特幣", "ETH-USD": "以太幣"}
RIDGE = 50.0


def download(tickers: list[str], **kwargs) -> pd.DataFrame:
    """yf.download, asking again one by one for tickers that came back empty.

    On a fresh machine yfinance's threads can collide on its cache ("database is locked") and lose a ticker.
    """
    import yfinance as yf

    kwargs = {"auto_adjust": True, "progress": False, "timeout": 20, **kwargs}
    df = yf.download(tickers, **kwargs)
    for t in tickers:
        for _ in range(2):
            if ("Close", t) in df and df[("Close", t)].notna().any():
                break
            print(f"重新下載 {t}")
            again = yf.download([t], **{**kwargs, "threads": False})
            if not again.empty:
                df = pd.concat([df.drop(columns=t, level=1, errors="ignore"), again], axis=1, sort=True)
    return df


def fill_missing_closes(df: pd.DataFrame, bars: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """Yahoo can take many hours to post the latest daily ETF close: use the session's last hourly bar meanwhile.

    ``bars`` are regular-hours closes in New York time; sessions after ``last`` (still open) are left alone.
    """
    late = bars.groupby(bars.index.date).last()
    late.index = pd.to_datetime(late.index)
    late = late.loc[:last]
    df = df.reindex(df.index.union(late.index))
    for t in late:
        recent = late[t].dropna()
        recent = recent[recent.index > df[("Close", t)].last_valid_index()]
        df.loc[recent.index, ("Close", t)] = recent
    return df


def daily(fresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily opens and closes: cached full history for the study, or a ``fresh`` recent download."""
    path = CACHE / "tonight_daily2.pkl"
    if fresh or not path.exists():
        df = download([*SECTORS, *ASIA, *MACRO, "^VIX", "^VIX3M"],
                      start="2023-06-01" if fresh else "2005-01-01")[["Open", "Close"]]
        if not fresh:
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_pickle(path)
        else:
            bars = download(list(SECTORS), period="5d", interval="1h")["Close"]
            df = fill_missing_closes(df, bars.tz_convert("America/New_York"),
                                     pd.Timestamp(last_closed_session(dt.datetime.now(dt.timezone.utc))))
    else:
        df = pd.read_pickle(path)
    return df["Open"], df["Close"]


def hourly(fresh: bool = False) -> pd.DataFrame:
    """Hourly closes of the overnight instruments, labelled by bar start in New York time."""
    path = CACHE / "tonight_hourly2.pkl"
    if fresh or not path.exists():
        h = download(list(OVERNIGHT), period="730d", interval="1h")["Close"]
        if not fresh:
            h.to_pickle(path)
    else:
        h = pd.read_pickle(path)
    h.index = h.index.tz_convert("America/New_York")
    return h


def last_by(h: pd.DataFrame, first_hour: int, last_hour: int) -> pd.DataFrame:
    """Per day, each instrument's last bar starting between the two hours."""
    x = h[(h.index.hour >= first_hour) & (h.index.hour <= last_hour)]
    x = x.groupby(x.index.date).last()
    x.index = pd.to_datetime(x.index)
    return x


def at_close(h: pd.DataFrame) -> pd.DataFrame:
    """Prices at the 16:00 close (the 15:00 bar), or the last ones before it when futures stopped early."""
    return last_by(h, 11, 15)


def futures_overnight(h: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Return of each instrument from the 16:00 New York close to 09:00 the next session."""
    pre, close = last_by(h, 8, 8), at_close(h)  # the 08:00 bar ends at 09:00
    sessions = sessions[sessions >= close.index[0]]
    out = (pre.reindex(sessions) / close.reindex(sessions).shift(1) - 1).iloc[1:]
    # Yahoo's hourly crypto starts later than the futures: neutral until then rather than losing those days.
    out[["BTC-USD", "ETH-USD"]] = out[["BTC-USD", "ETH-USD"]].fillna(0.0)
    return out.add_prefix("fut_")


def features(cl: pd.DataFrame, us: pd.DatetimeIndex) -> pd.DataFrame:
    """Inputs known before the open of each session in ``us`` (without the overnight instruments)."""
    asia = cl[ASIA].apply(lambda s: s.dropna().pct_change()).reindex(us).fillna(0.0).add_prefix("asia_")
    full = cl[["SPY", "QQQ", "XLE", "XLF", "IWM"]].reindex(us).pct_change(fill_method=None)
    macro = cl[list(MACRO)].apply(lambda s: s.dropna().pct_change()).reindex(us).shift(1).fillna(0.0)
    vix = cl["^VIX"].reindex(us).ffill()
    term = (vix / cl["^VIX3M"].reindex(us).ffill()).shift(1).rename("vix_term")
    return pd.concat([asia, full.shift(1).add_prefix("prev_"), macro.add_prefix("macro_"), term,
                      vix.shift(1).rename("vix"), vix.diff().shift(1).rename("vix_chg")], axis=1)


def fit_predict(train: pd.DataFrame, block: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts for ``block`` from a ridge fit on ``train`` (target in column ``y``), and whether each is among
    the largest fifth by the training days' standards."""
    mu, sd = train.mean(), train.std().replace(0, 1)
    a = ((train - mu) / sd).drop(columns="y").values
    b = np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (train["y"] - mu["y"]).values)
    p = ((block - mu) / sd).drop(columns="y").values @ b + mu["y"]
    return p, np.abs(p) >= np.quantile(np.abs(a @ b + mu["y"]), 0.8)


def walk_forward(x: pd.DataFrame, y: pd.Series, refit: str, min_train: int) -> pd.DataFrame:
    data = pd.concat([x, y.rename("y")], axis=1, sort=True).dropna()
    parts = []
    for _, block in data.groupby(data.index.to_period(refit)):
        train = data.loc[data.index < block.index[0]]
        if len(train) >= min_train:
            p, strong = fit_predict(train, block)
            parts.append(pd.DataFrame({"p": p, "strong": strong}, index=block.index))
    return pd.concat(parts) if parts else pd.DataFrame({"p": [], "strong": []})


def auc(score: pd.Series, flag: pd.Series) -> float:
    n1, n0 = int(flag.sum()), int((~flag).sum())
    return float((score.rank()[flag].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def edge(pred: pd.Series, y: pd.Series) -> tuple[float, float]:
    up = y > 0
    return float(((pred > 0) == up).mean()), float(max(up.mean(), 1 - up.mean()))


def report(label: str, x: pd.DataFrame, targets: dict[str, pd.DataFrame], refit: str, min_train: int, vol) -> None:
    print(f"\n===== {label} =====")
    for kind, ys in targets.items():
        print(f"--- {kind}\n{'':14}{'days':>6}{'hit':>7}{'base':>7}{'half1':>7}{'half2':>7}{'strong':>8}{'n':>5}{'simple':>8}  pass")
        passed = 0
        # Yardstick: just follow the overnight S&P 500 future (long test: the average Asian index).
        simple = x["fut_ES=F"] if "fut_ES=F" in x else x[[c for c in x if c.startswith("asia_")]].mean(axis=1)
        for t, name in SECTORS.items():
            y = ys[t].dropna()
            out = walk_forward(x, y, refit, min_train)
            if len(out) < 100:
                continue
            p, strong = out["p"], out["strong"].astype(bool)
            y = y.reindex(p.index)
            hit, base = edge(p, y)
            halves = [np.subtract(*edge(p.iloc[s], y.iloc[s])) for s in (slice(0, len(p) // 2), slice(len(p) // 2, None))]
            ok = min(halves) >= 0.02
            passed += ok
            print(f"{t:5}{name[:8]:9}{len(p):6}{hit:7.1%}{base:7.1%}{halves[0]:+7.1%}{halves[1]:+7.1%}"
                  f"{edge(p[strong], y[strong])[0] if strong.any() else np.nan:8.1%}{int(strong.sum()):5}"
                  f"{edge(simple.reindex(p.index), y)[0]:8.1%}  {'YES' if ok else ''}")
        print(f"passed: {passed}")
    y = targets["full"]["SPY"].dropna()
    p = walk_forward(x, y, refit, min_train)["p"]
    z = (y / vol["SPY"]).reindex(p.index)
    big = z.abs() >= 2
    vix = x["vix"].reindex(p.index)
    print(f"SPY big days {int(big.sum())}/{len(p)} | AUC big day either way: VIX {auc(vix, big):.2f}, "
          f"|forecast| {auc(p.abs(), big):.2f} | among big days, up vs down: {auc(p[big], z[big] > 0):.2f}")
    for word, days, right in (("falls", z <= -2, p < 0), ("rises", z >= 2, p > 0)):
        print(f"  big {word}: {int(days.sum())} days, direction right on {int((days & right).sum())}")


def cross_analysis(factors: pd.DataFrame, targets: dict[str, pd.DataFrame]) -> None:
    from statistics import NormalDist

    n_tests = factors.shape[1] * len(SECTORS) * len(targets)
    z_cut = NormalDist().inv_cdf(1 - 0.05 / n_tests / 2)
    print(f"\n===== factor x sector: {n_tests} pairs, |z| must exceed {z_cut:.2f} =====")
    for kind, ys in targets.items():
        both = pd.concat([factors, ys[list(SECTORS)]], axis=1).dropna()
        mid = len(both) // 2
        corr, h1, h2 = (q.rank().corr().loc[factors.columns, list(SECTORS)]
                        for q in (both, both.iloc[:mid], both.iloc[mid:]))
        keep = (corr.abs() * np.sqrt(len(both) - 1) > z_cut) & (h1 * h2 > 0)
        print(f"--- {kind}: {int(keep.sum().sum())} pairs survive (* = survives)")
        print(pd.DataFrame({t: [f"{corr.at[f, t]:+.2f}{'*' if keep.at[f, t] else ' '}" for f in corr.index]
                            for t in SECTORS}, index=corr.index).to_string())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    op, cl = daily()
    us = cl["SPY"].dropna().index
    c, o = cl[list(SECTORS)].reindex(us), op[list(SECTORS)].reindex(us)
    full, session = c.pct_change(fill_method=None), c / o - 1
    x = features(cl, us)
    vol = full.rolling(250, min_periods=60).std().shift(1)
    targets = {"full": full, "session": session}
    print("data through", us[-1].date())
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "long"):
        report("long test: Asia + yesterday", x, targets, "Y", 500, vol)
    if part == "long":
        return
    fut = futures_overnight(hourly(), us)
    xs = x.join(fut, how="inner").dropna()
    print("hourly factors", fut.index[0].date(), "to", fut.index[-1].date(), "usable days", len(xs))
    report("short test: plus futures at 09:00", xs, targets, "M", 120, vol)
    cross_analysis(xs[[c for c in xs if c.startswith(("fut_", "asia_"))]], targets)


if __name__ == "__main__":
    main()
