"""Daily totals of insider open-market trades (SEC Form 4), from the SEC's quarterly data sets.

The SEC asks automated downloads to name a contact, so set SEC_CONTACT_EMAIL in the environment or in .env
(git-ignored). It is sent only to sec.gov, in the User-Agent header.

Each quarter is reduced to one row per filing date and stored in data/backtest_cache/insider_daily.csv.
Filing dates, not trade dates: a trade is only known once it has been filed.

Usage: python scripts/fetch_insider_data.py [max_quarters]   # resumes where it stopped
"""

from __future__ import annotations

import io
import os
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from daily_alert import load_dotenv  # noqa: E402

PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
OUT = ROOT / "data" / "backtest_cache" / "insider_daily.csv"


def get(url: str, contact: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": f"ai-bubble-monitor personal research {contact}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def daily_totals(blob: bytes) -> pd.DataFrame:
    """Open-market purchases (code P) and sales (code S) by filing date: distinct issuers and dollars."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        def table(name: str, cols: list[str]) -> pd.DataFrame:
            return pd.read_csv(z.open(name), sep="\t", usecols=cols, dtype=str)

        filings = table("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        trades = table("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    t = trades[trades["TRANS_CODE"].isin(["P", "S"])].merge(filings[filings["DOCUMENT_TYPE"] == "4"], on="ACCESSION_NUMBER")
    t["date"] = pd.to_datetime(t["FILING_DATE"], format="%d-%b-%Y")
    t["usd"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce") * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
    g = t.groupby(["date", "TRANS_CODE"]).agg(issuers=("ISSUERCIK", "nunique"), usd=("usd", "sum")).unstack(fill_value=0)
    g.columns = [f"{'buy' if code == 'P' else 'sell'}_{what}" for what, code in g.columns]
    return g


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(ROOT / ".env")
    contact = os.environ.get("SEC_CONTACT_EMAIL")
    if not contact:
        sys.exit("請先在 .env 設定 SEC_CONTACT_EMAIL（只會送給 sec.gov）。")
    links = re.findall(r'href="([^"]*?(\d{4}q\d)_form345\.zip)"', get(PAGE, contact).decode("utf-8", "replace"))
    done = pd.read_csv(OUT, parse_dates=["date"]) if OUT.exists() else pd.DataFrame()
    have = set(done["quarter"]) if len(done) else set()
    todo = [(u if u.startswith("http") else f"https://www.sec.gov{u}", q) for u, q in links if q not in have]
    todo = todo[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    for i in range(0, len(todo), 3):  # three at a time: well under the SEC's limit of 10 requests a second
        batch = todo[i: i + 3]
        with ThreadPoolExecutor(3) as pool:
            blobs = list(pool.map(lambda job: get(job[0], contact), batch))
        for (_, quarter), blob in zip(batch, blobs):
            rows = daily_totals(blob).reset_index().assign(quarter=quarter)
            done = pd.concat([done, rows], ignore_index=True)
            print(quarter, len(rows), "天", flush=True)
        done = done.sort_values("date")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        done.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
