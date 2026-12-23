# AI Bubble Monitor v7.0

**Global Macro Regime Radar** — 15-Factor Weighted Stress Scoring System for AI Bubble Risk Assessment

[![Hourly Monitor](https://github.com/YenLin1988/ai-bubble-monitor/actions/workflows/hourly_monitor.yml/badge.svg)](https://github.com/YenLin1988/ai-bubble-monitor/actions/workflows/hourly_monitor.yml)

---

## What is this?

A real-time dashboard that monitors **whether the AI bubble is at risk of bursting** by combining 15 macroeconomic, financial, and sentiment indicators into a single weighted stress score (0-100).

The system classifies the current market regime into one of four states:

| Regime | Condition | Meaning |
|--------|-----------|---------|
| Expansion | Growth > 0 & Stress < 50 | Healthy growth, stay long |
| Overheating | Growth > 0 & Stress >= 50 | Late cycle, start hedging |
| Bust | Growth < 0 & Stress >= 50 | Bubble bursting, risk-off |
| Contraction | Growth < 0 & Stress < 50 | Bottom forming, accumulate |

---

## Dashboard Preview

### Regime Banner & KPI Cards
The top section shows the current regime classification, weighted stress score, and 15 real-time macro indicators across KPI cards.

### 15-Factor Risk Radar
A polar chart decomposing risk across all 15 dimensions, with a safe-zone overlay at score 30.

### Cluster Stress Decomposition
Four cluster cards showing weighted contributions from each risk group, with per-factor drill-down.

### AI CapEx Tracker
Quarterly capital expenditure for MSFT, GOOG, AMZN, and META, plus CapEx-as-%-of-revenue trend with a 25% danger threshold.

---

## 15-Factor Scoring Model

### Y-Axis: Weighted Stress Score (0-100)

Organized into 4 clusters:

#### Cluster A: Monetary Policy & Liquidity (33%)

| Factor | Source | Safe | Danger | Weight |
|--------|--------|------|--------|--------|
| 10Y Treasury Yield | FRED: GS10 / Yahoo: ^TNX | 3.5% | 5.0% | 7% |
| Fed Funds Rate | FRED: FEDFUNDS | 3.0% | 5.5% | 7% |
| Net Liquidity (Fed B/S - TGA - RRP) | FRED: WALCL, WTREGEN, RRPONTSYD | $6.2T | $5.4T | 7% |
| M2 Money Supply YoY | FRED: M2SL | +6% | -2% | 5% |
| JPY Liquidity Stress | Yahoo: JPY=X (USD/JPY + 20d momentum) | 150+ (stable) | 130 (liquidity crunch) | 7% |

#### Cluster B: Credit & Financial Conditions (19%)

| Factor | Source | Safe | Danger | Weight |
|--------|--------|------|--------|--------|
| 10Y-2Y Yield Curve | FRED: T10Y2Y | -0.8% | +0.2% | 7% |
| HY Credit Spread | FRED: BAMLH0A0HYM2 | 3.0% | 5.5% | 6% |
| Chicago Fed NFCI | FRED: NFCI | -0.5 | +0.5 | 6% |

#### Cluster C: Valuation & Sentiment (24%)

| Factor | Source | Safe | Danger | Weight |
|--------|--------|------|--------|--------|
| AI Sector EV/EBITDA | Yahoo Finance (NVDA, MSFT, META, GOOG, AMZN) | 25x | 45x | 7% |
| Buffett Indicator | FRED: NCBEILQ027S (Z.1 corporate equity, scaled to today by S&P 500) / GDP | 100% | 200% | 6% |
| VXN (Nasdaq Volatility) | Yahoo: ^VXN | 15 | 35 | 5% |
| U. Michigan Consumer Sentiment | FRED: UMCSENT | 70+ | <30 | 6% |

#### Cluster D: Macro & Inflation (24%)

| Factor | Source | Safe | Danger | Weight |
|--------|--------|------|--------|--------|
| US Dollar Index | Yahoo: DX-Y.NYB | 100 | 107 | 8% |
| Commodity Momentum (20d) | Yahoo: CL=F, GC=F | 0% | +10% | 8% |
| Unemployment Rate | FRED: UNRATE | 3.5% | 6.0% | 8% |

### X-Axis: AI Growth Momentum

| Component | Ticker(s) | Weight |
|-----------|-----------|--------|
| Taiwan Supply Chain | TSM, UMC, ASX | 20% |
| AI Infrastructure | MU, VRT | 15% |
| Semiconductor Equipment | ASML, AMAT, LRCX | 15% |
| AI Networking Chips | AVGO | 10% |
| SOX Semiconductor Index | ^SOX | 25% |
| Bitcoin (Risk Appetite Proxy) | BTC-USD | 15% |

---

## Additional Data Tracked (Not in Scoring)

| Indicator | Purpose |
|-----------|---------|
| FINRA Margin Debt | Leverage / speculation level |
| CBOE Put/Call Ratio | Options market fear gauge |
| VIX Fear Index | Market fear fallback when P/C unavailable |
| Hyperscaler CapEx (MSFT/GOOG/AMZN/META) | AI arms race spending intensity |
| Per-stock valuation matrix (P/E, P/S, P/FCF, PEG) | Individual AI stock health |
| Historical stress score archive | Trend analysis over time |
| Δ Stress velocity (24H / 7D / 30D) | Rate of stress change — speed matters |
| Historical crisis overlay (2000 / 2008 / 2022) | Pattern comparison with past bubbles |

---

## Conditional Alert System

The dashboard automatically triggers warnings when thresholds are breached. Optional external dispatch supports Email, Discord, and generic JSON webhooks. Telegram push is intentionally not included.

| Condition | Alert |
|-----------|-------|
| Consumer Sentiment < 55 | Recession early warning |
| NFCI > 0.2 | Financial conditions tightening |
| M2 YoY < -2% | Liquidity contraction (rare, high severity) |
| Buffett Indicator > 200% | Extreme market overvaluation |
| Stress Score >= 65 / 75 | Elevated / danger stress zone |
| 24H Stress Delta >= 5 | Fast stress acceleration |
| Bust regime | Negative AI momentum plus elevated macro stress |

External dispatch is disabled by default. Copy `.env.example`, set the channel credentials, and set `ALERTS_ENABLED=1`.

---

## Daily Early Warning & Entry Signals

`scripts/daily_alert.py` checks the index set by `ALERT_INDEX` (default `sox`, the Philadelphia Semiconductor index; also `ndx` or `spx`; the others appear as reference lines) once per finished US session (GitHub Actions: `daily_signals.yml`, 22:00 UTC Mon–Fri, with 2-hourly runs that catch up any session a delayed or dropped run missed) and pushes to Email / Discord / webhook when a signal changes.

**Early warning** (market within 10% of its 1-year high) — count of 5 conditions: HY spread +0.40pp in 20 days, small caps lagging 5%+ over 60 days, VIX/VIX3M ≥ 0.95, S&P 500 below its 50-day average, yield curve re-steepened after an inversion. Pushes at ≥ `ALERT_MIN_WARNING_LEVEL` (default 3), held for 5 trading days to avoid flip-flopping.

**Entry** (after a 15%+ decline) — *capitulation*: VIX spiked ≥ 35 and has fallen 20% from the spike; *combo*: at least two of {capitulation, HY spreads stop widening after a ≥1pp surge, VIX term structure back to contango} within 20 days. Candidate bottom signals (Coppock, weekly RSI, credit peak, VIX term structure, combo) are compared on 1990–2007 vs 2008–2026 by `python scripts/run_bottom_study.py` → `reports/bottom_study.html`.

**Rule position** — the daily status also reports the Faber 10-month-average state (decided on completed months only) and the exposure of the "trend × warning + capitulation re-entry" rule. In `python scripts/run_overlay_study.py` (→ `reports/overlay_study.html`) that rule matched buy-and-hold's return on the S&P 500 total-return index since 1990 with a -21% vs -55% max drawdown, and improved Sharpe in all 8 foreign markets tested. A notice is sent when the trend flips or the rule exposure changes.

**Tonight by sector** — `python scripts/tonight_forecast.py` (before 09:30 New York) forecasts yesterday's close → tonight's close for 15 sector ETFs from Asian closes, overnight futures, currencies, commodities and crypto; `--grade` scores past forecasts. `.github/workflows/tonight.yml` e-mails and logs the forecast (about 08:45 New York) and the grading (after the close) in `data/tonight_log.csv`; the e-mail also shows RSI(14) for the indexes and for the tickers in the optional `WATCHLIST` secret; news-based calls recorded with `--agent` go to `data/agent_log.csv`. `scripts/run_tonight_study.py` holds the evidence: direction is right about 55–67% of the time by sector, nearly all of it the opening gap; no tested factor predicts the move after the open.

**Tested and left out: insider trades** — `scripts/fetch_insider_data.py` + `scripts/run_insider_study.py` (SEC Form 4, 2006–2026). Heavy insider buying during a correction was followed by better 6-month returns in both halves, but not distinguishably from chance (p = 0.33 S&P 500, 0.41 SOX; only 7–8 episodes); scarce buying near highs did not warn of declines.

**Reliability & forward test** — the check of each week's last session also emails a weekly summary (this week's signal changes, current status, data health). If that email does not arrive, the pipeline has stopped. Failed or stale data sources trigger a "資料異常" alert, and a run that lacks essential data fails loudly. Every run appends that day's signals to `data/signal_log.csv` (committed back by the workflow); the weekly summary grades those logged signals against later prices, which is the only out-of-sample check that hindsight cannot touch.

Every message includes the signal's historical hit rate since 1990. Rules were fixed before backtesting. Historical results: `python scripts/run_signal_backtest.py` → `reports/signals_report.html`. Model backtest (v1 vs v2): `python scripts/run_backtest.py` → `reports/backtest_report.html`.

```bash
python scripts/daily_alert.py --status --dry-run   # show today's state without sending
```

---

## Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) with custom institutional dark theme
- **Charts**: [Plotly](https://plotly.com/python/) with Bloomberg-style color palette
- **Data**: [FRED](https://fred.stlouisfed.org/) (macroeconomic) + [Yahoo Finance](https://finance.yahoo.com/) (market data)
- **Automation**: GitHub Actions (hourly cron)
- **Storage**: SQLite for historical stress score archiving, with legacy JSON migration

---

## Quick Start

### Local Development

```bash
# Clone
git clone https://github.com/YenLin1988/ai-bubble-monitor.git
cd ai-bubble-monitor

# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run Ai_bubble_monitor.py
```

The dashboard will open at `http://localhost:8501`.

### Deploy to Streamlit Cloud

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io/)
3. Connect your GitHub account
4. Select `Ai_bubble_monitor.py` as the main file
5. Deploy

---

## Project Structure

```
ai-bubble-monitor/
  Ai_bubble_monitor.py          # Main Streamlit application
  bubble_monitor/               # Scoring, config, data quality, storage, alerts
  docs/
    ARCHITECTURE.md             # Runtime architecture and alert policy
  tests/                        # Focused unit tests for non-UI core logic
  requirements.txt              # Python dependencies
  .github/workflows/
    hourly_monitor.yml           # GitHub Actions hourly cron job
  .gitignore                    # Excludes local history file
  data/stress_history.sqlite3   # Auto-generated SQLite history (gitignored)
  README.md                    # This file
```

---

## Design Philosophy

This tool is built on the premise that **AI bubble risk cannot be measured by a single indicator**. Instead, it synthesizes signals across four domains:

1. **Is money getting more expensive?** (Monetary cluster)
2. **Is credit drying up?** (Credit cluster)
3. **Are valuations stretched beyond fundamentals?** (Valuation cluster)
4. **Is the real economy weakening?** (Macro cluster)

When all four clusters are elevated simultaneously while AI sector growth momentum turns negative, the system signals a **Bust** regime.

The scoring model uses a linear normalization between empirically calibrated "safe" and "danger" thresholds for each factor, then applies cluster-weighted averaging to produce the final stress score.

---

## Disclaimer

This tool is for **educational and research purposes only**. It does not constitute financial advice. Market data is delayed 15-20 minutes. Always consult a qualified financial advisor before making investment decisions.

---

## License

MIT

---

Built with Streamlit, Plotly, and data from FRED & Yahoo Finance.
