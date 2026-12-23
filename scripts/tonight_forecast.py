"""Tonight's US session by sector, forecast before the open. Best run in the last hour before 09:30 New York.

Usage:
    python scripts/tonight_forecast.py            # print the forecast only
    python scripts/tonight_forecast.py --agent "SPY=up,SMH=down"  # add a news-based view, scored separately
    python scripts/tonight_forecast.py --grade    # after the close: compare the log with what happened
    ... --send                                    # GitHub Actions (tonight.yml): do each job once: e-mail it and log it

What scripts/run_tonight_study.py found: the forecast covers yesterday's close to tonight's close. Nearly all of
its skill is the opening gap, which futures already show; nothing tested predicts the move after the open.
Each sector is printed with its own walk-forward hit rate, so weak ones are visible as weak.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_tonight_study as study  # noqa: E402
from bubble_monitor.alerts import Alert  # noqa: E402
from bubble_monitor.market_calendar import NEW_YORK, last_closed_session, next_trading_day  # noqa: E402
from bubble_monitor.notifications import dispatch_alerts  # noqa: E402

LOG_PATH = ROOT / "data" / "tonight_log.csv"
AGENT_PATH = ROOT / "data" / "agent_log.csv"  # separate file: written on the user's computer, the other by GitHub
COLUMNS = ["session", "ticker", "forecast", "strong", "reliable", "actual", "made_at"]
AGENT_COLUMNS = ["session", "ticker", "agent", "made_at"]
READY = dt.time(8, 0)  # New York; an earlier forecast does not count as the day's final one
MIN_EDGE = 0.02  # same margin over the base rate, in both halves, as the study's pass rule


def forecast(cl: pd.DataFrame, h: pd.DataFrame, last: pd.Timestamp, tonight: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """One row per sector for ``tonight``, plus the overnight moves so far."""
    days = cl["SPY"].dropna().index
    if last not in days:
        raise ValueError(f"{last:%Y-%m-%d} 的收盤價還沒公布，無法預測")
    us = days[days <= last].append(pd.DatetimeIndex([tonight]))
    full = cl[list(study.SECTORS)].reindex(us[:-1]).pct_change(fill_method=None)
    overnight = study.futures_overnight(h, us)
    now = h.ffill().iloc[-1] / study.at_close(h).loc[last] - 1
    overnight.loc[tonight] = now.add_prefix("fut_")
    x = study.features(cl, us).join(overnight, how="inner").dropna()
    if tonight not in x.index:
        raise ValueError("開盤前的資料不完整，無法預測")
    vol = full.rolling(60).std().iloc[-1]
    rows = []
    for t, name in study.SECTORS.items():
        y = full[t].dropna()
        past = study.walk_forward(x.drop(tonight), y, "M", 120)
        actual = y.reindex(past.index)
        train = pd.concat([x.drop(tonight), y.rename("y")], axis=1, sort=True).dropna()
        p, strong = (v[0] for v in study.fit_predict(train, x.loc[[tonight]].assign(y=0.0)))
        mid = len(past) // 2
        margins = [np.subtract(*study.edge(past["p"].iloc[s], actual.iloc[s])) for s in (slice(0, mid), slice(mid, None))]
        same = past["strong"] == strong
        rows.append({"ticker": t, "name": name, "forecast": p, "strong": bool(strong),
                     "hit_rate": study.edge(past["p"][same], actual[same])[0], "n": int(same.sum()),
                     "reliable": min(margins) >= MIN_EDGE, "daily_range": vol[t]})
    return pd.DataFrame(rows).set_index("ticker"), now


def fill_actual(log: pd.DataFrame, cl: pd.DataFrame) -> pd.DataFrame:
    """Add the move of every finished session that has none yet; recorded results are never rewritten."""
    ret = cl[list(study.SECTORS)].dropna(how="all").pct_change(fill_method=None).iloc[1:]
    log = log.copy()
    for i in log.index[log["actual"].isna()]:
        day = pd.Timestamp(log.at[i, "session"])
        if day in ret.index and pd.notna(ret.at[day, log.at[i, "ticker"]]):
            log.at[i, "actual"] = round(float(ret.at[day, log.at[i, "ticker"]]), 5)
    return log


def scores(log: pd.DataFrame, agent: pd.DataFrame) -> pd.DataFrame:
    """Finished forecasts with who got the direction right; ``agent`` holds the news-based calls."""
    done = log[log["actual"].notna()].merge(agent[["session", "ticker", "agent"]], on=["session", "ticker"], how="left")
    done["agent"] = done["agent"].fillna("")
    done["model_right"] = (done["forecast"] > 0) == (done["actual"] > 0)
    done["agent_right"] = ((done["agent"] == "up") == (done["actual"] > 0)).where(done["agent"].isin(["up", "down"]))
    return done


def grade_text(done: pd.DataFrame) -> str:
    if not len(done):
        return "還沒有可以對答案的預測。"
    session = done["session"].max()
    last = done[done["session"] == session]
    word = {"up": "偏漲", "down": "偏跌"}
    mark = {True: "✓", False: "✗"}
    lines = [f"{session} 對答案："]
    for r in last.sort_values("actual", ascending=False).itertuples():
        agent = f"；agent {word[r.agent]} {mark[bool(r.agent_right)]}" if r.agent in word else ""
        lines.append(f"{r.ticker:5}{study.SECTORS[r.ticker]}：實際 {r.actual:+.2%}，"
                     f"模型 {r.forecast:+.2%} {mark[bool(r.model_right)]}{agent}")
    always = max((done["actual"] > 0).mean(), (done["actual"] <= 0).mean())
    lines.append(f"\n累計 {done['session'].nunique()} 晚、{len(done)} 筆：模型 {done['model_right'].mean():.0%}，"
                 f"永遠猜同一邊 {always:.0%}")
    strong = done[done["strong"].astype(bool)]
    if len(strong):
        lines.append(f"其中強訊號 {len(strong)} 筆：模型 {strong['model_right'].mean():.0%}")
    judged = done[done["agent_right"].notna()]
    if len(judged):
        lines.append(f"agent 看新聞的判斷 {len(judged)} 筆：agent {judged['agent_right'].astype(bool).mean():.0%}，"
                     f"同樣這幾筆模型 {judged['model_right'].mean():.0%}")
    if done["session"].nunique() < 40:
        lines.append("同一晚的類股常一起漲跌，累積不到約 40 晚之前，準確率還不能下結論。")
    return "\n".join(lines)


def read_log(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype={"session": str, "ticker": str, "agent": str, "made_at": str})


def stamp(now: dt.datetime) -> str:
    return now.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def record_agent(calls: str, tonight: str, now: dt.datetime) -> None:
    """Store "SPY=up,SMH=down" as tonight's news-based view, replacing an earlier one for the same sector."""
    rows = []
    for call in calls.split(","):
        ticker, _, side = call.strip().partition("=")
        if ticker not in study.SECTORS or side not in ("up", "down"):
            sys.exit(f"無法記錄 {call!r}：格式是 SPY=up 或 SPY=down")
        rows.append([tonight, ticker, side, stamp(now)])
    log = pd.concat([read_log(AGENT_PATH, AGENT_COLUMNS), pd.DataFrame(rows, columns=AGENT_COLUMNS)], ignore_index=True)
    log.drop_duplicates(["session", "ticker"], keep="last").to_csv(AGENT_PATH, index=False)
    print(f"已記錄 agent 對 {tonight} 的判斷")


def is_final(log: pd.DataFrame, tonight: dt.date) -> bool:
    """Was tonight's forecast already made in the last stretch before the open?"""
    made = pd.to_datetime(log.loc[log["session"] == tonight.isoformat(), "made_at"], format="%Y-%m-%d %H:%M UTC", utc=True)
    return bool((made >= pd.Timestamp(dt.datetime.combine(tonight, READY, NEW_YORK))).any())


def forecast_text(table: pd.DataFrame, moves: pd.Series, tonight: dt.date, now: dt.datetime) -> str:
    lines = [f"{tonight} 美股分類股預測（紐約時間 {now:%m/%d %H:%M} 的資料；昨收到今晚收盤）",
             "隔夜變動：" + "、".join(f"{study.OVERNIGHT[k]} {v:+.2%}" for k, v in moves.items()), ""]
    for t, r in table.sort_values("forecast", ascending=False).iterrows():
        side = "偏漲" if r["forecast"] > 0 else "偏跌"
        note = "" if r["reliable"] else "（未通過穩定度檢驗）"
        lines.append(f"{t:5}{r['name']}：{side} {r['forecast']:+.2%}，訊號{'強' if r['strong'] else '弱'}，"
                     f"過去同類準確率 {r['hit_rate']:.0%}（{r['n']} 次），平常單日波動 ±{r['daily_range']:.1%}{note}")
    lines += ["", "大部分準確度來自期貨已反映的開盤跳空；開盤後的走勢，回測找不到能預測的因子。不是投資建議。"]
    return "\n".join(lines)


def rsi(price: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's relative strength index."""
    move = price.diff()
    up, down = (x.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean() for x in (move, -move))
    return 100 - 100 / (1 + up / down)


def rsi_text(watchlist: str, last: pd.Timestamp) -> str:
    """RSI(14) of the main indexes and the ``watchlist`` ("AAA,BBB") at the last close.

    The watchlist is private while GitHub's run log is public: nothing here may print a ticker.
    """
    names = {"^SOX": "費城半導體", "^NDX": "那斯達克 100", "SPY": "S&P 500"}
    tickers = [*names, *(t.strip().upper() for t in watchlist.split(",") if t.strip())]
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            df = study.download(tickers, period="2y")[["Close"]]
            bars = study.download(tickers, period="5d", interval="1h")["Close"].tz_convert("America/New_York")
            close = study.fill_missing_closes(df, bars, last)["Close"].loc[:last]
    except Exception as exc:  # the forecast must still go out
        return f"RSI 今天無法取得（{type(exc).__name__}）。"
    finally:
        logging.disable(logging.NOTSET)
    lines = ["RSI(14)（低於 30 為超賣，高於 70 為超買）"]
    for t in tickers:
        r = rsi(close[t].dropna()) if t in close else pd.Series(dtype=float)
        if r.notna().sum() < 6:
            lines.append(f"{names.get(t, t)}：沒有資料")
            continue
        now, state = r.iloc[-1], "超賣" if r.iloc[-1] < 30 else "超買" if r.iloc[-1] > 70 else "中性"
        old = "" if r.index[-1] == last else f"，資料只到 {r.index[-1]:%m/%d}"
        lines.append(f"{names.get(t, t)}：{now:.0f}（{state}），5 個交易日前 {r.iloc[-6]:.0f}{old}")
    lines.append("回測（2005 年起）：指數超賣後 5 個交易日平均反彈約 2%；超買沒有賣出的參考價值；個股都不穩定。")
    return "\n".join(lines)


def send(key: str, title: str, text: str) -> None:
    """E-mail ``text``; stops the run before anything is logged if every channel fails, so a later run retries."""
    results = dispatch_alerts([Alert(key, "info", title, text)])
    for r in results:
        print(f"{r['channel']}: {r['status']}")
    if results and all(r["status"].startswith("error") for r in results):
        sys.exit("發送失敗，這次不記錄。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", action="store_true", help="compare logged forecasts with what happened")
    ap.add_argument("--agent", metavar="CALLS", help='record a news-based view for tonight, e.g. "SPY=up,SMH=down"')
    ap.add_argument("--send", action="store_true", help="e-mail the result, and skip what was already done")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    now = dt.datetime.now(NEW_YORK)
    last = last_closed_session(now)
    log = read_log(LOG_PATH, COLUMNS)
    if args.grade:
        waiting = log["actual"].isna() & (log["session"] <= last.isoformat())
        if args.send and not waiting.any():
            print("沒有新的預測可以對答案。")
            return
        graded = fill_actual(log, study.daily(fresh=True)[1].loc[: pd.Timestamp(last)]) if waiting.any() else log
        text = grade_text(scores(graded, read_log(AGENT_PATH, AGENT_COLUMNS)))
        print(text)
        if args.send:
            if graded["actual"].notna().sum() == log["actual"].notna().sum():
                print("收盤價還沒公布，下次再對答案。")
                return
            send(f"tonight-grade-{last}", f"{last} 分類股預測對答案", text)
            graded.to_csv(LOG_PATH, index=False)
        return
    tonight = next_trading_day(last)
    if args.send and (tonight != now.date() or is_final(log, tonight)):
        print("今天休市，或今晚的預測已經完成。")
        return
    if now >= dt.datetime.combine(tonight, dt.time(9, 30), NEW_YORK):
        sys.exit("美股已經開盤，開盤前預測不再適用。")
    if args.agent:
        record_agent(args.agent, tonight.isoformat(), now)
        return

    _, cl = study.daily(fresh=True)
    table, moves = forecast(cl, study.hourly(fresh=True), pd.Timestamp(last), pd.Timestamp(tonight))
    text = forecast_text(table, moves, tonight, now)
    print(text)
    extra = rsi_text(os.environ.get("WATCHLIST", ""), pd.Timestamp(last))
    if not args.send:  # on the user's own computer: show everything, log nothing, or GitHub would think tonight is done
        print("\n" + extra)
        return
    send(f"tonight-{tonight}", f"{tonight} 美股分類股開盤前預測", text + "\n\n" + extra)
    out = table.reset_index()
    out["session"], out["actual"], out["made_at"] = tonight.isoformat(), np.nan, stamp(now)
    out["forecast"] = out["forecast"].round(5)
    # A rerun before the open replaces tonight's rows.
    pd.concat([log[log["session"] != tonight.isoformat()], out[COLUMNS]], ignore_index=True).to_csv(LOG_PATH, index=False)


if __name__ == "__main__":
    main()
