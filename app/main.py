"""
Crisis Watch v2 (Extreme Scenario Stage Monitor)

ASCII Architecture
==================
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

Overview:
(1) Assumes an extreme scenario narrative and generates stage scores (A-F) plus a stage classification.
(2) Market data via yfinance: USDKRW, KOSPI, VIX, KRE, VNQ/REITs, and more.
(3) FRED (optional): SOFR, financial stress index, via pandas-datareader DataReader.
(4) Rule-based scoring: thresholds add points and hits.
(5) Early warning (YELLOW): softer thresholds for initial drift.
(6) Outputs: console report + JSON snapshots + PNG visuals + (optional) Telegram alerts.
(7) Auto snapshots: save 30-day comparison analysis when Stage D/E enters.
(8) Optional manual_event_feed.json for regime-shift signals (Stage F).

Optional env:
  TELEGRAM_BOT_TOKEN
  TELEGRAM_CHAT_ID
"""

from __future__ import annotations

import os
import time
import json
import math
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
# pandas-datareader depends on distutils, which is removed in Python 3.13.
try:
    import distutils.version  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - import-time shim
    try:
        import setuptools._distutils as distutils  # type: ignore
        sys.modules["distutils"] = distutils
        sys.modules["distutils.version"] = distutils.version
    except Exception as e:
        raise ModuleNotFoundError(
            "distutils is required by pandas-datareader; install setuptools"
        ) from e

import pandas_datareader.data as web
import requests
import typer
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# Config
# =========================

@dataclass(frozen=True)
class Rule:
    metric: str
    warn_if_gt: Optional[float] = None
    warn_if_lt: Optional[float] = None
    score: int = 1
    explain: str = ""

    def triggered(self, value: float) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if self.warn_if_gt is not None and value > self.warn_if_gt:
            return True
        if self.warn_if_lt is not None and value < self.warn_if_lt:
            return True
        return False


@dataclass(frozen=True)
class StageSpec:
    """
    Stage A~F, each with its own rules and (optional) gate rules.
    - rules: contribute to stage score
    - gates: if any gate triggers, stage is considered "active" even with low score (optional)
    """
    key: str
    name: str
    rules: List[Rule]
    gates: List[Rule]  # stronger signals
    min_score_active: int = 3  # default threshold to call stage active


@dataclass
class MonitorConfig:
    interval_minutes: int = 60
    lookback_days: int = 120
    out_dir: str = "crisis_watch_out"

    tickers: Dict[str, str] = None
    fred_series: Dict[str, str] = None

    # event feed (manual / semi-automated)
    # Example file: {"events":[{"key":"capital_control","active":true,"note":"..."}]}
    event_feed_path: str = "manual_event_feed.json"

    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None


def default_config() -> MonitorConfig:
    return MonitorConfig(
        interval_minutes=60,
        lookback_days=180,
        out_dir="crisis_watch_out",
        tickers={
            "USDKRW": "KRW=X",
            "KOSPI": "^KS11",
            "VIX": "^VIX",
            "KRE": "KRE",      # US regional banks ETF proxy
            "VNQ": "VNQ",      # US REIT proxy
            "SPY": "SPY",      # S&P 500 proxy
            "TLT": "TLT",      # US long bond proxy
            "GLD": "GLD",      # Gold proxy
            # Optional extras you can add:
            # "DXY": "DX-Y.NYB",  # DXY can be flaky on yfinance
            # "QQQ": "QQQ",
        },
        fred_series={
            "SOFR": "SOFR",
            "STLFSI": "STLFSI4",
        },
        event_feed_path=os.getenv("EVENT_FEED_PATH", "manual_event_feed.json"),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
    )


# =========================
# Data Fetchers
# =========================

def fetch_yf_history(ticker: str, days: int) -> pd.DataFrame:
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=days)
    # Use per-ticker history to avoid yfinance's shared download state in threads.
    df = (
        yf.Ticker(ticker)
        .history(start=start.date(), end=end.date(), interval="1d", actions=False)
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned empty for {ticker}")
    # Keep columns as-is; only lowercase plain string columns.
    df.columns = [c if isinstance(c, tuple) else str(c).lower() for c in df.columns]
    df.index = pd.to_datetime(df.index)
    return df


def fetch_fred_series(series_id: str, days: int, name: Optional[str] = None) -> pd.DataFrame:
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    df = web.DataReader(series_id, "fred", start, end)
    label = name or series_id
    df.columns = [str(label) for _ in df.columns]
    df.index = pd.to_datetime(df.index)
    return df


def find_close_columns(df: pd.DataFrame) -> List:
    close_cols = []
    for col in df.columns:
        if isinstance(col, tuple):
            parts = [str(p).lower() for p in col]
            if "close" in parts:
                close_cols.append(col)
        else:
            col_l = str(col).lower()
            if col_l in ("close", "adj close", "adjclose"):
                close_cols.append(col)
    return close_cols


def select_close_series(df: pd.DataFrame, sym: str) -> Tuple[pd.Series, Any]:
    matches = find_close_columns(df)
    if not matches:
        raise KeyError(f"close column not found for {sym}: {list(df.columns)}")
    if len(matches) > 1:
        raise RuntimeError(f"Duplicate close columns for {sym}: {matches}")
    series = df[matches[0]]
    if isinstance(series, pd.DataFrame):
        raise RuntimeError(f"Unexpected DataFrame close column for {sym}: {series.columns}")
    return series.dropna(), matches[0]


def fetch_yf_data(cfg: MonitorConfig) -> Dict[str, pd.DataFrame]:
    yf_data: Dict[str, pd.DataFrame] = {}
    tickers = cfg.tickers or {}
    if not tickers:
        return yf_data
    max_workers = min(8, len(tickers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(fetch_yf_history, tkr, cfg.lookback_days): (key, tkr)
            for key, tkr in tickers.items()
        }
        for future in as_completed(future_map):
            key, tkr = future_map[future]
            try:
                yf_data[key] = future.result()
                print(f"[INFO] yfinance fetch ok: {key} ({tkr})")
            except Exception as e:
                print(f"[WARN] yfinance fetch failed: {key} ({tkr}) -> {e}")
    return yf_data


def read_event_feed(path: str) -> Dict[str, Any]:
    """
    Manual feed to capture "policy / regime" signals that markets won't expose cleanly.
    Return normalized dict:
      {
        "events": {
          "capital_control": {"active": True, "note": "..."},
          "bank_withdrawal_limit": {"active": False, "note": ""},
          ...
        }
      }
    """
    if not os.path.exists(path):
        return {"events": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {"events": {}}

    events_map: Dict[str, Any] = {}
    for e in raw.get("events", []):
        key = str(e.get("key", "")).strip()
        if not key:
            continue
        events_map[key] = {
            "active": bool(e.get("active", False)),
            "note": str(e.get("note", "")).strip(),
            "ts": str(e.get("ts", "")).strip(),
        }
    return {"events": events_map}


# =========================
# Metrics
# =========================

def pct_change(series: pd.Series, n: int) -> float:
    if len(series) < n + 1:
        return float("nan")
    return float((series.iloc[-1] / series.iloc[-1 - n] - 1.0) * 100.0)


def rolling_vol_pct(series: pd.Series, window: int = 20) -> float:
    if len(series) < window + 1:
        return float("nan")
    rets = series.pct_change().dropna()
    vol = rets.tail(window).std() * math.sqrt(252) * 100.0
    return float(vol)


def max_drawdown_pct(series: pd.Series, window: int = 60) -> float:
    """
    Max drawdown over trailing window, expressed in % (negative).
    """
    if len(series) < window:
        return float("nan")
    s = series.tail(window)
    peak = s.cummax()
    dd = (s / peak - 1.0) * 100.0
    return float(dd.min())

def normalize_vix_value(v: float) -> float:
    """
    VIX sanity check.
    Typical VIX range is ~8 to 80 (extreme spikes may go higher but rarely > 120).
    If absurdly high, try scale correction; otherwise drop.
    """
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return float("nan")

    # If it's already in plausible range, keep it
    if 1.0 <= v <= 120.0:
        return float(v)

    # Common scaling issue: 411.9 -> 41.19
    if 120.0 < v <= 1200.0:
        v2 = v / 10.0
        if 1.0 <= v2 <= 120.0:
            return float(v2)

    # If still absurd, treat as missing
    return float("nan")

def compute_latest_metrics(yf_data: Dict[str, pd.DataFrame], fred_data: Dict[str, pd.DataFrame], event_feed: Dict[str, Any]) -> Dict[str, float]:
    latest: Dict[str, float] = {}

    def close(sym: str) -> pd.Series:
        series, _ = select_close_series(yf_data[sym], sym)
        return series

    # Levels
    if "VIX" in yf_data:
        raw_vix = float(close("VIX").iloc[-1])
        latest["VIX_level"] = normalize_vix_value(raw_vix)
        latest["VIX_level_raw"] = raw_vix

    # USDKRW stress
    if "USDKRW" in yf_data:
        s = close("USDKRW")
        latest["USDKRW_level"] = float(s.iloc[-1])
        latest["USDKRW_1d_change_pct"] = pct_change(s, 1)
        latest["USDKRW_5d_change_pct"] = pct_change(s, 5)
        latest["USDKRW_20d_change_pct"] = pct_change(s, 20)
        latest["USDKRW_vol_20d_pct"] = rolling_vol_pct(s, 20)

    # KOSPI
    if "KOSPI" in yf_data:
        s = close("KOSPI")
        latest["KOSPI_5d_change_pct"] = pct_change(s, 5)
        latest["KOSPI_20d_change_pct"] = pct_change(s, 20)
        latest["KOSPI_mdd_60d_pct"] = max_drawdown_pct(s, 60)

    # Risk proxies
    for sym in ["SPY", "KRE", "VNQ", "TLT", "GLD"]:
        if sym in yf_data:
            s = close(sym)
            latest[f"{sym}_1d_change_pct"] = pct_change(s, 1)
            latest[f"{sym}_5d_change_pct"] = pct_change(s, 5)
            latest[f"{sym}_20d_change_pct"] = pct_change(s, 20)
            latest[f"{sym}_mdd_60d_pct"] = max_drawdown_pct(s, 60)

    # VIX momentum
    if "VIX" in yf_data:
        s = close("VIX")
        latest["VIX_5d_change_pct"] = pct_change(s, 5)

    # FRED
    for name, df in fred_data.items():
        ser = df[name].dropna()
        if not ser.empty:
            latest[f"{name}_level"] = float(ser.iloc[-1])

    # Event feed to metrics (binary)
    # If active => 1.0 else 0.0
    events = event_feed.get("events", {})
    for k, v in events.items():
        latest[f"EVENT_{k}"] = 1.0 if v.get("active") else 0.0
    default_events = [
        "EVENT_capital_control",
        "EVENT_bank_withdrawal_limit",
        "EVENT_cbdc_mandate",
        "EVENT_market_halt",
    ]
    for k in default_events:
        latest.setdefault(k, 0.0)

    return latest


# =========================
# Stage Specs (A~F)
# =========================

def build_stage_specs() -> List[StageSpec]:
    """
    Thresholds are intentionally "early warning" and are meant to be tuned.
    A: USD liquidity / funding stress
    B: Banking stress
    C: CRE trigger zone
    D: Forced liquidation / margin-call cascade
    E: KRW defense breakdown
    F: Regime-shift events (policy/control/CBDC)
    """
    A = StageSpec(
        key="A",
        name="달러 유동성/단기자금시장 동결 조짐",
        rules=[
            Rule("SOFR_level", warn_if_gt=6.0, score=4, explain="SOFR 스파이크(펀딩 스트레스)"),
            Rule("STLFSI_level", warn_if_gt=1.5, score=2, explain="금융 스트레스 지수 상승"),
            Rule("VIX_5d_change_pct", warn_if_gt=40, score=2, explain="공포 급증(5일)"),
            Rule("SPY_5d_change_pct", warn_if_lt=-3.0, score=2, explain="대체 A: 위험자산 5일 급락"),
            Rule("USDKRW_vol_20d_pct", warn_if_gt=12.0, score=1, explain="대체 A: 환율 변동성 상승"),
        ],
        gates=[
            Rule("SOFR_level", warn_if_gt=7.0, score=1, explain="SOFR 임계(게이트)"),
        ],
        min_score_active=4,
    )

    B = StageSpec(
        key="B",
        name="은행 시스템 스트레스(지방은행 정리 구간)",
        rules=[
            Rule("KRE_20d_change_pct", warn_if_lt=-12.0, score=4, explain="지역은행 20일 급락"),
            Rule("KRE_mdd_60d_pct", warn_if_lt=-20.0, score=3, explain="지역은행 60일 최대낙폭 심화"),
            Rule("VIX_level", warn_if_gt=28, score=2, explain="리스크 오프 강화"),
        ],
        gates=[
            Rule("KRE_1d_change_pct", warn_if_lt=-5.0, score=1, explain="지역은행 일중 급락(게이트)"),
        ],
        min_score_active=5,
    )

    C = StageSpec(
        key="C",
        name="CRE(상업용 부동산) 트리거 구간",
        rules=[
            Rule("VNQ_20d_change_pct", warn_if_lt=-12.0, score=3, explain="리츠/부동산 20일 급락"),
            Rule("VNQ_mdd_60d_pct", warn_if_lt=-18.0, score=3, explain="리츠 60일 최대낙폭 심화"),
            Rule("KRE_20d_change_pct", warn_if_lt=-10.0, score=2, explain="은행과 동행 급락(부동산 익스포저)"),
        ],
        gates=[
            Rule("VNQ_1d_change_pct", warn_if_lt=-4.0, score=1, explain="리츠 일중 급락(게이트)"),
        ],
        min_score_active=5,
    )

    D = StageSpec(
        key="D",
        name="강제 청산/마진콜 도미노(현금화 장세)",
        rules=[
            Rule("VIX_level", warn_if_gt=35, score=4, explain="패닉 국면"),
            Rule("SPY_20d_change_pct", warn_if_lt=-10.0, score=3, explain="주식 20일 급락"),
            Rule("TLT_5d_change_pct", warn_if_lt=-3.5, score=2, explain="채권도 같이 매도(현금화)"),
            Rule("GLD_5d_change_pct", warn_if_lt=-3.5, score=2, explain="금도 같이 매도(현금화)"),
        ],
        gates=[
            Rule("SPY_1d_change_pct", warn_if_lt=-3.0, score=1, explain="지수 일중 급락(게이트)"),
        ],
        min_score_active=6,
    )

    E = StageSpec(
        key="E",
        name="원화/한국 방어선 붕괴 조짐",
        rules=[
            Rule("USDKRW_5d_change_pct", warn_if_gt=3.5, score=4, explain="환율 5일 급등"),
            Rule("USDKRW_vol_20d_pct", warn_if_gt=16.0, score=2, explain="환율 변동성 급증"),
            Rule("KOSPI_20d_change_pct", warn_if_lt=-10.0, score=2, explain="코스피 20일 급락"),
            Rule("KOSPI_mdd_60d_pct", warn_if_lt=-18.0, score=2, explain="코스피 60일 최대낙폭 심화"),
        ],
        gates=[
            Rule("USDKRW_1d_change_pct", warn_if_gt=1.5, score=1, explain="환율 일중 급등(게이트)"),
        ],
        min_score_active=6,
    )

    # Regime shift events: MUST come from manual feed (binary metrics)
    F = StageSpec(
        key="F",
        name="체제 전환 이벤트(자본통제/인출제한/CBDC 강제)",
        rules=[
            Rule("EVENT_capital_control", warn_if_gt=0.5, score=6, explain="자본/외환 통제 조치"),
            Rule("EVENT_bank_withdrawal_limit", warn_if_gt=0.5, score=6, explain="인출 제한/영업 제한"),
            Rule("EVENT_cbdc_mandate", warn_if_gt=0.5, score=8, explain="CBDC 지갑 의무화/강제성"),
            Rule("EVENT_market_halt", warn_if_gt=0.5, score=5, explain="시장 거래정지/결제 리스크"),
        ],
        gates=[
            Rule("EVENT_cbdc_mandate", warn_if_gt=0.5, score=1, explain="CBDC 강제(게이트)"),
            Rule("EVENT_bank_withdrawal_limit", warn_if_gt=0.5, score=1, explain="인출 제한(게이트)"),
        ],
        min_score_active=6,  # 사실상 이벤트가 켜지면 바로 active
    )

    return [A, B, C, D, E, F]


def build_early_warning_rules() -> List[Rule]:
    """
    Softer "yellow" thresholds to surface early risk drift.
    """
    return [
        Rule("VIX_level", warn_if_gt=20, score=1, explain="조기경보: VIX 상승"),
        Rule("USDKRW_vol_20d_pct", warn_if_gt=8.0, score=1, explain="조기경보: 환율 변동성 상승"),
        Rule("SPY_20d_change_pct", warn_if_lt=-5.0, score=1, explain="조기경보: 주식 20일 약세"),
    ]


# =========================
# Scoring & Classification
# =========================

def score_stage(latest: Dict[str, float], spec: StageSpec) -> Tuple[int, List[str], bool]:
    """
    Returns: (score, hits, gate_active)
    """
    score = 0
    hits: List[str] = []

    # rules contribute to score
    for r in spec.rules:
        v = latest.get(r.metric, float("nan"))
        if r.triggered(v):
            score += r.score
            hits.append(f"- {r.metric}: {v:.4g} | {r.explain} [+{r.score}]")

    # gates: strong signals
    gate_active = False
    gate_hits = []
    for g in spec.gates:
        v = latest.get(g.metric, float("nan"))
        if g.triggered(v):
            gate_active = True
            gate_hits.append(f"- {g.metric}: {v:.4g} | {g.explain} [GATE]")

    if gate_hits:
        hits.append("[GATES]")
        hits.extend(gate_hits)

    return score, hits, gate_active


def evaluate_early_warning(latest: Dict[str, float], rules: List[Rule]) -> Tuple[int, List[str]]:
    score = 0
    hits: List[str] = []
    for r in rules:
        v = latest.get(r.metric, float("nan"))
        if r.triggered(v):
            score += r.score
            hits.append(f"{r.metric}={_format_metric_value(v)} ({_format_rule_threshold(r)})")
    return score, hits


def classify_stage(stage_scores: Dict[str, int], stage_actives: Dict[str, bool]) -> Dict[str, Any]:
    """
    Two outputs:
      - dominant_stage: max score stage (tie -> later stage wins because escalation)
      - stage_progression: inferred chain likelihood
    """
    # escalation order
    order = ["A", "B", "C", "D", "E", "F"]

    # dominant stage: by score, tie-break by later stage (more severe)
    best = None
    best_score = -1
    for k in order:
        s = stage_scores.get(k, 0)
        if s > best_score:
            best_score = s
            best = k
        elif s == best_score and s > 0:
            # tie -> choose later stage
            best = k

    active_list = [k for k in order if stage_actives.get(k, False)]
    severity_index = order.index(best) if best in order else 0

    # progression heuristic:
    # if earlier stages active, later stages risk rises.
    progression = []
    for i, k in enumerate(order):
        if stage_actives.get(k, False):
            # mark this stage as currently active
            progression.append({"stage": k, "status": "active"})
        else:
            # if any earlier stage active, mark as "watch"
            earlier_active = any(stage_actives.get(order[j], False) for j in range(i))
            if earlier_active:
                progression.append({"stage": k, "status": "watch"})
            else:
                progression.append({"stage": k, "status": "calm"})

    return {
        "dominant_stage": best,
        "dominant_score": best_score,
        "active_stages": active_list,
        "severity_index": severity_index,
        "progression": progression,
    }


def build_human_summary(
    classification: Dict[str, Any],
    specs: Dict[str, StageSpec],
    stage_scores: Dict[str, int],
    early_score: int,
    early_hits: List[str],
) -> str:
    dom = classification["dominant_stage"]
    active = classification["active_stages"]
    lines = []
    lines.append(f"DOMINANT: {dom} - {specs[dom].name} (score={classification['dominant_score']})")
    if active:
        lines.append(f"ACTIVE: {', '.join(active)}")
    else:
        lines.append("ACTIVE: none (early/quiet)")
    # quick ladder
    ladder = " > ".join([f"{k}({stage_scores.get(k,0)})" for k in ["A","B","C","D","E","F"]])
    lines.append(f"SCORES: {ladder}")
    if early_hits:
        lines.append(f"YELLOW: score={early_score} | " + ", ".join(early_hits))
    else:
        lines.append("YELLOW: none")
    return "\n".join(lines)


def send_telegram(bot_token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text}
    r = requests.post(url, json=payload, timeout=20)
    r.raise_for_status()


# =========================
# Main Loop
# =========================

def _format_rule_threshold(rule: Rule) -> str:
    if rule.warn_if_gt is not None:
        return f"> {rule.warn_if_gt:g}"
    if rule.warn_if_lt is not None:
        return f"< {rule.warn_if_lt:g}"
    return "n/a"


def _format_metric_value(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{value:.4g}"


def _print_stage_metrics(spec: StageSpec, latest: Dict[str, float]) -> None:
    print(f"\n--- Stage {spec.key}: {spec.name} | metrics ---")
    for r in spec.rules:
        v = latest.get(r.metric, float("nan"))
        hit = "HIT" if r.triggered(v) else "ok"
        print(f"- {r.metric}: {_format_metric_value(v)} | {_format_rule_threshold(r)} | score={r.score} | {hit}")
    if spec.gates:
        print("[GATES]")
        for g in spec.gates:
            v = latest.get(g.metric, float("nan"))
            hit = "HIT" if g.triggered(v) else "ok"
            print(f"- {g.metric}: {_format_metric_value(v)} | {_format_rule_threshold(g)} | gate | {hit}")


def _max_stage_score(spec: StageSpec) -> int:
    return sum(r.score for r in spec.rules if r.score > 0)


def _save_stage_score_plot(stage_scores: Dict[str, int], out_dir: str, ts: str) -> str:
    keys = ["A", "B", "C", "D", "E", "F"]
    vals = [stage_scores.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(keys, vals, color="#3c7dd9")
    ax.set_title("Stage Scores")
    ax.set_ylabel("Score")
    ax.set_xlabel("Stage")
    out_path = os.path.join(out_dir, f"stage_scores_{ts}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _load_recent_snapshots(out_dir: str, limit: int = 30) -> List[Dict[str, Any]]:
    files = [
        f for f in os.listdir(out_dir)
        if f.startswith("snapshot_") and f.endswith(".json")
    ]
    if not files:
        return []
    files.sort()
    recent_files = files[-limit:]
    snapshots = []
    for fname in recent_files:
        path = os.path.join(out_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                snapshots.append(json.load(f))
        except Exception:
            continue
    return snapshots


def _save_stage_heatmap(out_dir: str, ts: str, limit: int = 30) -> Optional[str]:
    snapshots = _load_recent_snapshots(out_dir, limit=limit)
    if not snapshots:
        return None
    keys = ["A", "B", "C", "D", "E", "F"]
    matrix = []
    labels = []
    for snap in snapshots:
        scores = snap.get("stage_scores", {})
        row = [scores.get(k, 0) for k in keys]
        matrix.append(row)
        labels.append(snap.get("timestamp", "")[-6:])
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Stage Score Heatmap (recent)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    out_path = os.path.join(out_dir, f"stage_heatmap_{ts}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _save_risk_thermometer(total_score: int, max_score: int, out_dir: str, ts: str) -> str:
    max_score = max(max_score, 1)
    fig, ax = plt.subplots(figsize=(5, 1.6))
    ax.barh([0], [max_score], color="#f0f0f0")
    ax.barh([0], [min(total_score, max_score)], color="#d94b3c")
    ax.set_xlim(0, max_score)
    ax.set_yticks([])
    ax.set_xlabel(f"Total Score: {total_score}/{max_score}")
    ax.set_title("Risk Thermometer")
    out_path = os.path.join(out_dir, f"risk_thermometer_{ts}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _build_escalation_analysis(yf_data: Dict[str, pd.DataFrame], window: int = 30) -> Dict[str, Any]:
    out: Dict[str, Any] = {"window_days": window, "tickers": {}}
    for sym in ["SPY", "KRE", "VNQ", "TLT", "GLD", "KOSPI", "USDKRW", "VIX"]:
        if sym in yf_data:
            series, col = select_close_series(yf_data[sym], sym)
            if len(series) > window:
                pct = pct_change(series, window)
            else:
                pct = float("nan")
            out["tickers"][sym] = {
                "close_col": str(col),
                "current": float(series.iloc[-1]) if not series.empty else float("nan"),
                "change_window_pct": pct,
                "points": len(series),
            }
    return out


def run_once(cfg: MonitorConfig, verbose: bool = False) -> Dict[str, Any]:
    os.makedirs(cfg.out_dir, exist_ok=True)

    # 0) event feed
    event_feed = read_event_feed(cfg.event_feed_path)

    # 1) yfinance
    yf_data = fetch_yf_data(cfg)
    if verbose:
        print("\n[DATA CHECK]")
        for sym in ["SPY", "KRE", "VNQ", "TLT", "GLD", "KOSPI", "USDKRW", "VIX"]:
            if sym in yf_data:
                series, col = select_close_series(yf_data[sym], sym)
                last_val = _format_metric_value(series.iloc[-1]) if not series.empty else "nan"
                idx_min = series.index.min() if not series.empty else None
                idx_max = series.index.max() if not series.empty else None
                count = len(series)
                print(f"{sym} close_col={col!r} last={last_val} range={idx_min}..{idx_max} count={count}")
                if sym == "GLD":
                    print(f"{sym} tail(5):\n{series.tail(5)}")

    # 2) FRED (optional)
    fred_data: Dict[str, pd.DataFrame] = {}
    if cfg.fred_series:
        for name, series_id in cfg.fred_series.items():
            try:
                fred_data[name] = fetch_fred_series(series_id, cfg.lookback_days, name=name)
                print(f"[INFO] FRED fetch ok: {name} ({series_id})")
            except Exception as e:
                print(f"[WARN] FRED fetch failed: {name} ({series_id}) -> {e}")
    else:
        print("[INFO] No FRED series configured; skipping FRED metrics.")
    if verbose:
        print("\n[DATA SAMPLE]")
        for sym, df in yf_data.items():
            print(f"{sym} tail(2):\n{df.tail(2)}")
        for name, df in fred_data.items():
            print(f"{name} tail(2):\n{df.tail(2)}")

    # 3) metrics
    latest = compute_latest_metrics(yf_data, fred_data, event_feed)

    # 4) stage scoring
    specs_list = build_stage_specs()
    specs = {s.key: s for s in specs_list}
    early_rules = build_early_warning_rules()

    stage_scores: Dict[str, int] = {}
    stage_hits: Dict[str, List[str]] = {}
    stage_actives: Dict[str, bool] = {}

    for s in specs_list:
        score, hits, gate_active = score_stage(latest, s)
        stage_scores[s.key] = score
        stage_hits[s.key] = hits
        # active if score >= min or gate hit
        stage_actives[s.key] = (score >= s.min_score_active) or gate_active

    total_score = sum(stage_scores.values())
    early_score, early_hits = evaluate_early_warning(latest, early_rules)

    # 5) classify
    classification = classify_stage(stage_scores, stage_actives)
    summary = build_human_summary(classification, specs, stage_scores, early_score, early_hits)

    # 6) snapshot save
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prev_snapshots = _load_recent_snapshots(cfg.out_dir, limit=1)
    prev_stage_actives = prev_snapshots[0].get("stage_actives", {}) if prev_snapshots else {}
    snapshot = {
        "timestamp": ts,
        "total_score": total_score,
        "latest": latest,
        "stage_scores": stage_scores,
        "stage_actives": stage_actives,
        "classification": classification,
        "early_warning": {
            "score": early_score,
            "hits": early_hits,
        },
        "event_feed": event_feed,
        "stage_hits": stage_hits,
    }
    out_path = os.path.join(cfg.out_dir, f"snapshot_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    # 6b) stage visuals
    try:
        _save_stage_score_plot(stage_scores, cfg.out_dir, ts)
        _save_stage_heatmap(cfg.out_dir, ts, limit=30)
        max_total = sum(_max_stage_score(s) for s in specs_list)
        _save_risk_thermometer(total_score, max_total, cfg.out_dir, ts)
    except Exception as e:
        print(f"[WARN] visualization failed: {e}")

    # 6c) escalation snapshot when D/E enters
    entered_late = any(
        stage_actives.get(k, False) and not prev_stage_actives.get(k, False)
        for k in ["D", "E"]
    )
    if entered_late:
        escalation = {
            "timestamp": ts,
            "stage_actives": stage_actives,
            "stage_scores": stage_scores,
            "analysis": _build_escalation_analysis(yf_data, window=30),
            "snapshot_path": out_path,
        }
        esc_path = os.path.join(cfg.out_dir, f"escalation_{ts}.json")
        try:
            with open(esc_path, "w", encoding="utf-8") as f:
                json.dump(escalation, f, ensure_ascii=False, indent=2)
            print(f"[INFO] escalation snapshot saved: {esc_path}")
        except Exception as e:
            print(f"[WARN] escalation snapshot failed: {e}")

    # 7) print report
    print("=" * 90)
    print(f"[{ts}] TOTAL SCORE = {total_score}")
    print(summary)
    print("\n[DETAIL TRIGGERS]")
    for k in ["A","B","C","D","E","F"]:
        print(f"\n--- Stage {k}: {specs[k].name} | score={stage_scores[k]} | active={stage_actives[k]} ---")
        if stage_hits[k]:
            print("\n".join(stage_hits[k]))
        else:
            print("(no triggers)")
    if verbose:
        print("\n[DETAIL METRICS]")
        for k in ["A", "B", "C", "D", "E", "F"]:
            _print_stage_metrics(specs[k], latest)

    # 8) Telegram (optional)
    # Alert condition: either total_score high OR any late-stage active
    late_active = any(stage_actives.get(k, False) for k in ["D", "E", "F"])
    if cfg.telegram_bot_token and cfg.telegram_chat_id and (total_score >= 10 or late_active):
        msg = f"[CrisisWatchV2]\n{summary}\nTOTAL={total_score}\nOut={out_path}"
        try:
            send_telegram(cfg.telegram_bot_token, cfg.telegram_chat_id, msg)
            print("[INFO] Telegram alert sent.")
        except Exception as e:
            print(f"[WARN] Telegram alert failed: {e}")

    return snapshot


def main(verbose: bool = False):
    """Run the continuous monitor loop.

    Usage:
      uv run -m app.main
      uv run -m app.main --verbose
    """
    cfg = default_config()
    while True:
        try:
            run_once(cfg, verbose=verbose)
        except Exception as e:
            print(f"[ERROR] run failed: {e}")
        time.sleep(cfg.interval_minutes * 60)


app = typer.Typer(add_completion=False)


@app.callback(invoke_without_command=True)
def cli(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print all stage metrics each run."),
) -> None:
    if ctx.invoked_subcommand is None:
        main(verbose=verbose)


@app.command("quick-check")
def quick_check() -> None:
    """Print recent close values per ticker to validate data integrity.

    Usage:
      uv run -m app.main quick-check
    """
    cfg = default_config()
    yf_data = fetch_yf_data(cfg)
    for sym in ["SPY", "KRE", "VNQ", "TLT", "GLD", "KOSPI", "USDKRW", "VIX"]:
        if sym in yf_data:
            df = yf_data[sym]
            print(sym, df.columns)
            close_cols = find_close_columns(df)
            if close_cols:
                print(sym, df[close_cols].tail(3))


if __name__ == "__main__":
    app()
