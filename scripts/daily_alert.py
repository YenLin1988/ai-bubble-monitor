"""Daily early-warning / entry-signal check on finished US sessions.

Each run handles every finished session that is not in the forward-test log yet, in order,
so a delayed or skipped run is caught up by the next one and no session is reported twice.

Usage:
    python scripts/daily_alert.py            # check new sessions, send alerts only when a signal changes
    python scripts/daily_alert.py --status   # also send today's status even if nothing changed
    python scripts/daily_alert.py --weekly   # also send the weekly summary (automatic after the week's last session)
    python scripts/daily_alert.py --dry-run  # print what would be sent, send nothing, do not log
    python scripts/daily_alert.py --retry    # frequent runs: only work if a session or a data outage is outstanding

Channels come from environment variables (or a local .env file); see .env.example.
Sending requires ALERTS_ENABLED=1. ALERT_INDEX picks the tracked index: sox (default), ndx or spx.
Every non-dry run appends the new sessions to data/signal_log.csv (the forward-test record).
"""

from __future__ import annotations

import argparse
import json
import datetime as dt
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bubble_monitor import daily_signals as ds  # noqa: E402
from bubble_monitor import signal_log  # noqa: E402
from bubble_monitor.alerts import Alert  # noqa: E402
from bubble_monitor.health import load_with_health  # noqa: E402
from bubble_monitor.market_calendar import is_last_session_of_week, last_closed_session  # noqa: E402
from bubble_monitor.notifications import dispatch_alerts, enabled_channels  # noqa: E402

CACHE_DIR = ROOT / "data" / "backtest_cache"
LOG_PATH = ROOT / "data" / "signal_log.csv"
PENDING_PATH = ROOT / "data" / "pending_retry.json"  # retry marker, committed by the workflow
FRED_IDS = {"hy": "BAMLH0A0HYM2", "baa10y": "BAA10Y", "t10y2y": "T10Y2Y"}
YAHOO_IDS = {"spx": "^GSPC", "ndx": "^NDX", "sox": "^SOX", "rut": "^RUT", "vix_daily": "^VIX", "vix3m_daily": "^VIX3M"}
MAX_CATCH_UP = 10  # sessions; after a longer stop, older signals are no longer worth sending
ESSENTIAL = ("spx",)  # plus the tracked index; FRED credit/curve data is optional (conditions read "unknown")
SEVERITY = {"warning_up": "warning", "warning_clear": "info", "entry": "info", "trend": "info",
            "exit": "critical", "exit_watch": "warning",
            "position": "warning", "data": "warning"}

# Backtest evidence quoted in position-change alerts (scripts/run_index_study.py, price index, 1990-2026).
INDEXES = {
    "sox": ("費城半導體 SOX", "費城半導體 1994–2026：年化 19.5% 對一直持有 15.1%，最大回撤 -51% 對 -87%；"
                           "2008 年後報酬相近（19.6% 對 19.3%）、最大回撤 -33% 對 -59%。"
                           "保護主要來自 10 個月均線，早期警示對 SOX 幾乎沒有鑑別力"),
    "ndx": ("那斯達克 100","那斯達克 100 1990–2026：年化報酬與一直持有相同（14.1%），最大回撤 -39% 對 -83%；"
                         "但 2008 年後每年約少賺 2 個百分點"),
    "spx": ("S&P 500", "S&P 500 1990–2026：年化報酬與一直持有相近，最大回撤 -21% 對 -55%；8 個海外市場夏普值全部變好"),
}


def read_pending() -> dict | None:
    """The retry marker: present while a run had to fall back to old data."""
    try:
        return json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_pending(now: dt.datetime, problems: list[str]) -> None:
    since = (read_pending() or {}).get("since") or now.strftime("%Y-%m-%d %H:%M UTC")
    PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    PENDING_PATH.write_text(json.dumps({"since": since, "problems": problems}, ensure_ascii=False, indent=1),
                            encoding="utf-8")


def complete_through(raw: dict, required: tuple[str, ...], last_session: dt.date,
                     problems: list[str] = ()) -> pd.Timestamp:
    """Last session that every live Yahoo series covers.

    Series with a reported problem (old cached copy, feed that stopped) must not hold back the
    others, except the ``required`` ones, without which nothing can be computed.
    """
    broken = {k for k, ticker in YAHOO_IDS.items() if any(p.startswith(f"{ticker}：") for p in problems)}
    return min(min(raw[k].index[-1] for k in YAHOO_IDS if k in raw and (k in required or k not in broken)),
               pd.Timestamp(last_session))


def sessions_to_process(index: pd.DatetimeIndex, log: pd.DataFrame, index_key: str) -> pd.DatetimeIndex:
    """Sessions after the last logged one (only the latest when this index has no log yet)."""
    logged = log.loc[log["index"] == index_key, "date"]
    if not len(logged):
        return index[-1:]
    return index[index > pd.Timestamp(logged.max())][-MAX_CATCH_UP:]


def clear_pending() -> None:
    PENDING_PATH.unlink(missing_ok=True)


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def status_text(name: str, sig, pos, others: list[tuple[str, object]] = ()) -> str:
    today = sig.iloc[-1]
    lvl = int(today["warning_level"])
    lines = [f"{sig.index[-1]:%Y-%m-%d} {name} 狀態",
             f"距一年高點 {today['dd_1y']:+.1%}，VIX {today['vix']:.1f}"]
    if today["near_high"]:
        lines.append(f"早期警示：{ds.WARNING_LEVEL_NAMES[lvl]}（{lvl}/5）")
        lines += [f"  {'●' if today[f'w_{c}'] else '○'} {label}" for c, label in ds.WARNING_CONDITIONS.items()]
    else:
        lines.append("已進入修正區（跌幅 >10%），改看進場訊號：")
        lines += [f"  {'●' if today[f'e_{k}'] else '○'} {label}" for k, label in ds.ENTRY_SIGNALS.items()]
    ma10, price = pos.attrs["ma10_provisional"], pos.attrs["price"]
    gap = price / ma10 - 1
    if pos["trend"].iloc[-1] >= 1:
        lines.append(f"出場訊號（10 個月均線）：未觸發；目前價格距均線 {gap:+.1%}，"
                     "月底收盤跌破均線才會出場")
    else:
        lines.append(f"出場訊號（10 個月均線）：已觸發，空手中；目前價格距均線 {gap:+.1%}，"
                     "月底收盤站回均線才會重新進場")
    lines.append(f"規則部位（均線 × 警示 + 恐慌進場）：{pos['target'].iloc[-1]:.0%}")
    for other_name, other_sig in others:
        o = other_sig.iloc[-1]
        lines.append(f"參考 {other_name}：距一年高點 {o['dd_1y']:+.1%}，早期警示 {int(o['warning_level'])}/5")
    return "\n".join(lines)


def events_for(sig, fwd, target, evidence: str, min_level: int):
    """Events for the last row of ``sig``."""
    events = ds.todays_events(sig, fwd, min_warning_level=min_level)
    t = target.loc[: sig.index[-1]].dropna()
    pos = ds.position_frame(t, sig.loc[t.index])
    events += ds.position_events(pos, f"{sig.index[-1]:%Y-%m-%d}", evidence)
    return events, pos


def weekly_text(name, sig, fwd, target, evidence, min_level, status, problems, card_text) -> str:
    lines = ["本週摘要（每週最後一個交易日收盤後寄出；沒收到這封信代表系統可能停擺，請到 GitHub Actions 檢查）", ""]
    week = []
    for i in range(max(len(sig) - 5, 2), len(sig) + 1):
        evs, _ = events_for(sig.iloc[:i], fwd.iloc[:i], target, evidence, min_level)
        week += [f"  {sig.index[i - 1]:%m/%d} {e.title}" for e in evs]
    lines.append("本週訊號變化：" if week else "本週訊號變化：無")
    lines += week
    lines += ["", status, "", card_text, "",
              "資料狀態：" + ("全部正常" if not problems else "；".join(problems))]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="send today's status even without a new signal")
    ap.add_argument("--weekly", action="store_true", help="send the weekly summary")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry", action="store_true",
                    help="only if an earlier run fell back to old data: re-check, and send an updated report once it is fixed")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(ROOT / ".env")

    # GitHub Actions passes unset variables as empty strings, so fall back on "" too.
    index_key = (os.environ.get("ALERT_INDEX") or "sox").lower().lstrip("^")
    if index_key not in INDEXES:
        sys.exit(f"ALERT_INDEX must be one of {list(INDEXES)}, got {index_key!r}")
    name, evidence = INDEXES[index_key]
    min_level = int(os.environ.get("ALERT_MIN_WARNING_LEVEL") or "3")
    now = dt.datetime.now(dt.timezone.utc)
    last_session = last_closed_session(now)

    pending = read_pending()
    logged = signal_log.read_log(LOG_PATH)
    if args.retry and pending is None and (logged.loc[logged["index"] == index_key, "date"]
                                           >= last_session.isoformat()).any():
        print("沒有待處理的交易日或待補發的報告，結束。")
        return

    raw, problems = load_with_health(FRED_IDS, YAHOO_IDS, CACHE_DIR, 6 * 3600, now.date(), last_session)
    for p in problems:
        print("資料問題：", p)
    failed = [p for p in problems if "下載失敗" in p]
    missing = [k for k in (*ESSENTIAL, index_key) if k not in raw]
    if args.retry and pending and (failed or missing):
        print(f"資料仍未恢復（自 {pending['since']} 起），不寄信，稍後再試。")
        return
    if missing:
        alert = Alert(f"data-fatal-{now:%Y-%m-%d}", "critical", "資料異常：今天無法計算訊號",
                      "缺少必要資料：" + "、".join(missing) + "。\n" + "\n".join(problems)
                      + "\n\n系統會每 2 小時重試一次，資料恢復後自動寄出今天的報告。")
        print(f"[CRITICAL] {alert.title}\n{alert.message}")
        if not args.dry_run:
            write_pending(now, problems)
            dispatch_alerts([alert])
        sys.exit(1)

    # Stop at the last session every price series covers, so no day is judged on half-updated prices.
    through = complete_through(raw, (*ESSENTIAL, index_key), last_session, problems)
    raw = {k: s.loc[:through] if k in YAHOO_IDS else s for k, s in raw.items()}
    if through < pd.Timestamp(last_session):
        print(f"{last_session} 的收盤價還沒齊全，先算到 {through:%Y-%m-%d}，稍後再補。")

    d = ds.build_daily_frame(raw)
    target = raw[index_key].reindex(d.index).ffill(limit=2)
    sig = ds.compute_signals(d, None if index_key == "spx" else raw[index_key])
    fwd = ds.forward_outcomes(target.ffill())
    new = sessions_to_process(sig.index, logged, index_key)
    recovered = pending is not None and not failed
    # A repaired data outage re-checks the latest session even though it was already logged.
    days = new if len(new) or not recovered else sig.index[-1:]

    events, rows = [], []
    for day in days:
        day_sig = sig.loc[:day]
        day_events, day_pos = events_for(day_sig, fwd.loc[:day], target, evidence, min_level)
        events += [(day, e) for e in day_events]
        rows.append(signal_log.make_row(index_key, day_sig, day_pos, target.loc[:day].dropna().iloc[-1],
                                        len(problems), now))
    pos = events_for(sig, fwd, target, evidence, min_level)[1]

    others = [(INDEXES[k][0], ds.compute_signals(d, None if k == "spx" else raw[k]))
              for k in INDEXES if k != index_key and k in raw]
    status = status_text(name, sig, pos, others)
    print(status, "\n")
    print("本次處理的交易日：" + ("、".join(f"{x:%Y-%m-%d}" for x in days) or "無"))

    log = signal_log.with_rows(logged, rows)
    card_text = signal_log.scorecard_text(signal_log.scorecard(log, index_key, target, min_level), name)

    def title(day, e) -> str:
        return e.title if day == sig.index[-1] else f"（補發 {day:%m/%d} 的訊號）{e.title}"

    if recovered:
        # Data is back: one combined, corrected report for today instead of re-sending each event.
        body = [f"原本在 {pending['since']} 的檢查有資料下載失敗，現在已恢復，以下是用最新資料重新計算的結果。", "", status]
        if events:
            body += ["", "訊號："] + [f"• {title(day, e)}\n  {e.message}" for day, e in events]
        alerts = [Alert(f"{index_key}-recovered-{now:%Y-%m-%d-%H}", "info", f"[{name}] 資料已恢復：更新後的今日報告",
                        "\n".join(body))]
    else:
        alerts = [Alert(f"{index_key}-{e.key}", SEVERITY[e.kind], f"[{name}] {title(day, e)}", e.message)
                  for day, e in events]
    if problems and not recovered and (len(new) or failed):
        note = "\n\n系統會每 2 小時重試一次，資料恢復後自動寄出更新後的報告。" if failed else ""
        alerts.append(Alert(f"data-{now:%Y-%m-%d}", "warning", "資料異常（訊號仍照算，但可能不準）",
                            "\n".join(problems) + note))
    if args.status:
        alerts.append(Alert(f"{index_key}-status-{sig.index[-1]:%Y-%m-%d}", "info", f"[{name}] 每日狀態", status))
    if args.weekly or any(is_last_session_of_week(day.date()) for day in new):
        alerts.append(Alert(f"{index_key}-weekly-{sig.index[-1]:%Y-%m-%d}", "info", f"[{name}] 本週摘要",
                            weekly_text(name, sig, fwd, target, evidence, min_level, status, problems, card_text)))
    for a in alerts:
        print(f"[{a.severity.upper()}] {a.title}\n{a.message}\n")
    if not alerts:
        print("今天沒有新訊號。")
    if args.dry_run:
        print("(dry run，未發送、未記錄)")
        return
    results = dispatch_alerts(alerts)
    if alerts and not results:
        print(f"未發送：ALERTS_ENABLED={os.environ.get('ALERTS_ENABLED', '0')}，已設定的通道：{enabled_channels() or '無'}")
    for r in results:
        print(f"{r['channel']}: {r['status']}")
    if results and all(r["status"].startswith("error") for r in results):
        # Leave the sessions unlogged (and any retry marker in place) so the next run sends them again.
        sys.exit("所有通道都發送失敗，這次不記錄，下次執行會重新發送。")

    signal_log.append_rows(LOG_PATH, rows)
    if failed:
        write_pending(now, problems)
    else:
        clear_pending()  # a session that is only late needs no marker: it stays due until it is logged


if __name__ == "__main__":
    main()
