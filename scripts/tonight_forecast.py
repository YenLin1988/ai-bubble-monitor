"""Tonight's US session by sector, forecast before the open. Best run in the last hour before 09:30 New York.

Usage:
    python scripts/tonight_forecast.py            # print the forecast and add it to data/tonight_log.csv
    python scripts/tonight_forecast.py --dry-run  # print only
    python scripts/tonight_forecast.py --agent "SPY=up,SMH=down"  # add a news-based view, scored separately
    python scripts/tonight_forecast.py --grade    # after the close: compare the log with what happened

What scripts/run_tonight_study.py found: the forecast covers yesterday's close to tonight's close. Nearly all of
its skill is the opening gap, which futures already show; nothing tested predicts the move after the open.
Each sector is printed with its own walk-forward hit rate, so weak ones are visible as weak.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_tonight_study as study  # noqa: E402
from bubble_monitor.market_calendar import NEW_YORK, last_closed_session, next_trading_day  # noqa: E402

LOG_PATH = ROOT / "data" / "tonight_log.csv"
COLUMNS = ["session", "ticker", "forecast", "strong", "reliable", "agent", "made_at"]
MIN_EDGE = 0.02  # same margin over the base rate, in both halves, as the study's pass rule


def forecast(cl: pd.DataFrame, h: pd.DataFrame, last: pd.Timestamp, tonight: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """One row per sector for ``tonight``, plus the overnight moves so far."""
    days = cl["SPY"].dropna().index
    if last not in days:
        raise ValueError(f"{last:%Y-%m-%d} 的收盤價還沒公布，無法預測")
    us = days[days <= last].append(pd.DatetimeIndex([tonight]))
    full = cl[list(study.SECTORS)].reindex(us[:-1]).pct_change(fill_method=None)
    overnight = study.futures_overnight(h, us)
    now = h.ffill().iloc[-1] / study.at_hour(h, 15).loc[last] - 1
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


def scores(log: pd.DataFrame, cl: pd.DataFrame) -> pd.DataFrame:
    """Logged forecasts whose session has finished, with the actual move and who got the direction right."""
    ret = cl[list(study.SECTORS)].dropna(how="all").pct_change(fill_method=None).iloc[1:]
    done = log[pd.to_datetime(log["session"]).isin(ret.index)].copy()
    done["actual"] = [ret.at[pd.Timestamp(s), t] for s, t in zip(done["session"], done["ticker"])]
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


def read_log() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(LOG_PATH, dtype={"session": str, "agent": str})


def record_agent(calls: str, tonight: str) -> None:
    """Store "SPY=up,SMH=down" next to tonight's model forecasts."""
    log = read_log()
    for call in calls.split(","):
        ticker, side = call.strip().split("=")
        row = (log["session"] == tonight) & (log["ticker"] == ticker)
        if side not in ("up", "down") or not row.any():
            sys.exit(f"無法記錄 {call!r}：要先跑過今晚的預測，格式是 SPY=up 或 SPY=down")
        log.loc[row, "agent"] = side
    log.to_csv(LOG_PATH, index=False)
    print(f"已記錄 agent 對 {tonight} 的判斷")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--grade", action="store_true", help="compare logged forecasts with what happened")
    ap.add_argument("--agent", metavar="CALLS", help='record a news-based view for tonight, e.g. "SPY=up,SMH=down"')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    now = dt.datetime.now(NEW_YORK)
    last = last_closed_session(now)
    if args.grade:
        print(grade_text(scores(read_log(), study.daily(fresh=True)[1].loc[: pd.Timestamp(last)])))
        return
    tonight = next_trading_day(last)
    if now >= dt.datetime.combine(tonight, dt.time(9, 30), NEW_YORK):
        sys.exit("美股已經開盤，開盤前預測不再適用。")
    if args.agent:
        record_agent(args.agent, tonight.isoformat())
        return

    _, cl = study.daily(fresh=True)
    table, moves = forecast(cl, study.hourly(fresh=True), pd.Timestamp(last), pd.Timestamp(tonight))
    print(f"{tonight} 美股分類股預測（紐約時間 {now:%m/%d %H:%M} 的資料；昨收到今晚收盤）")
    print("隔夜變動：" + "、".join(f"{study.OVERNIGHT[k]} {v:+.2%}" for k, v in moves.items()) + "\n")
    for t, r in table.sort_values("forecast", ascending=False).iterrows():
        side = "偏漲" if r["forecast"] > 0 else "偏跌"
        note = "" if r["reliable"] else "（未通過穩定度檢驗）"
        print(f"{t:5}{r['name']}：{side} {r['forecast']:+.2%}，訊號{'強' if r['strong'] else '弱'}，"
              f"過去同類準確率 {r['hit_rate']:.0%}（{r['n']} 次），平常單日波動 ±{r['daily_range']:.1%}{note}")
    if not args.dry_run:
        out = table.reset_index()
        out["session"], out["agent"] = tonight.isoformat(), ""
        out["forecast"] = out["forecast"].round(5)
        out["made_at"] = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        log = read_log()  # a rerun before the open replaces tonight's rows
        pd.concat([log[log["session"] != tonight.isoformat()], out[COLUMNS]], ignore_index=True).to_csv(LOG_PATH, index=False)


if __name__ == "__main__":
    main()
