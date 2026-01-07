# RiskSentinel

Crisis Watch v2 monitors market and macro signals to score stages A-F, detect early warning drift, and generate alerts plus visuals.

## Objective
This app exists to track early warning signals for an extreme scenario thesis: liquidity buffers drain, CRE and regional banks trigger, policy response stalls, and capital controls/CBDC mandates appear. The checklist behind it emphasizes:
- Funding stress signals (SOFR spikes, repo stress, CP freezes) as first-order warnings.
- Regional bank/CRE drawdowns as structural triggers.
- Forced liquidation behavior when equities, bonds, and gold sell together.
- KRW defense breakdown as a local systemic risk marker.
- Regime-shift events (controls, withdrawal limits, CBDC mandates) as final-stage triggers.
For full scenario assumptions and the checklist, see `docs/scenario.md` and `docs/scenario_checklist.md`.

## Features
- Stage scoring (A-F) with rule/gate thresholds.
- Early-warning "yellow" line based on softer thresholds.
- Data sources: yfinance for market data, FRED via pandas-datareader for macro series.
- Optional event feed for regime-shift signals.
- PNG visuals: stage score bar chart, recent heatmap, and risk thermometer.
- Auto escalation snapshot when Stage D/E becomes active.
- Typer CLI with verbose diagnostics and quick-check utility.

## Architecture (ASCII)
```
  +-------------------+        +--------------------------+
  |  MonitorConfig    | -----> |  Data Fetchers           |
  |  (tickers, flags) |        |  yfinance / FRED(PDR)    |
  +-------------------+        +--------------------------+
             |                           |
             v                           v
  +-------------------+        +--------------------------+
  |  Metrics Engine   | -----> |  Threshold Rules         |
  |  pct/vol/levels   |        |  score + hits            |
  +-------------------+        +--------------------------+
             |                           |
             v                           v
  +-------------------+        +--------------------------+
  |  Early Warning    | -----> |  Stage Summary           |
  |  (yellow)         |        |  dominant/active/yellow  |
  +-------------------+        +--------------------------+
             |                           |
             v                           v
  +-------------------+        +--------------------------+
  |  Visuals (PNG)    | -----> |  Escalation Snapshots    |
  |  bar/heatmap/therm|        |  auto on D/E enter       |
  +-------------------+        +--------------------------+
             |
             v
  +-------------------+
  |  Reporting        |
  |  console + JSON   |
  +-------------------+
```

## Requirements
- Python 3.13+

## Install
```
uv sync
```

## Run
Main loop:
```
uv run -m app.main
```

Verbose mode (adds data checks, samples, and full stage metrics):
```
uv run -m app.main --verbose
```

Quick check (validate close columns and recent values):
```
uv run -m app.main quick-check
```

## Output
- JSON snapshots: `crisis_watch_out/snapshot_YYYYMMDD_HHMMSS.json`
- PNG visuals: `crisis_watch_out/stage_scores_*.png`, `stage_heatmap_*.png`, `risk_thermometer_*.png`
- Escalation snapshot (when Stage D/E enters): `crisis_watch_out/escalation_*.json`

## Configuration
Defaults live in `app/main.py` under `default_config()`:
- `tickers` (yfinance symbols)
- `fred_series` (FRED series IDs via pandas-datareader)
- `interval_minutes`, `lookback_days`, `out_dir`
- `event_feed_path`

Optional env:
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

## Event Feed
Provide a manual event feed JSON for Stage F signals (defaults to `manual_event_feed.json`). Example:
```json
{
  "events": {
    "capital_control": {"active": false},
    "bank_withdrawal_limit": {"active": false},
    "cbdc_mandate": {"active": false},
    "market_halt": {"active": false}
  }
}
```

## Notes
- FRED fetch uses pandas-datareader; no API key required.
- Visuals are generated with matplotlib using the non-GUI Agg backend.

## License
MIT. See `LICENSE`.
