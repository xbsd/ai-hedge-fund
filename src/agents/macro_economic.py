"""Macro-Economic Agent

Leverages Alpha Vantage economic indicator APIs (GDP, CPI, unemployment,
federal funds rate, treasury yield) to assess macroeconomic conditions and
generate trading signals. Particularly useful for macro-driven strategies
like Stanley Druckenmiller's approach.
"""

from __future__ import annotations

import json
from langchain_core.messages import HumanMessage

from src.graph.state import AgentState, show_agent_reasoning
from src.tools.api import get_economic_indicator, get_earnings
from src.utils.api_key import get_api_key_from_state
from src.utils.progress import progress


def macro_economic_agent(state: AgentState, agent_id: str = "macro_economic_agent"):
    """Analyze macroeconomic conditions using Alpha Vantage economic data.

    Evaluates:
    1. GDP growth trajectory
    2. Inflation (CPI) trends
    3. Labor market health (unemployment)
    4. Monetary policy stance (federal funds rate)
    5. Yield curve / treasury yields
    6. Per-ticker earnings surprises

    Produces a bullish/bearish/neutral signal for each ticker based on
    macro conditions and the company's earnings performance.
    """
    data = state["data"]
    end_date = data["end_date"]
    tickers = data["tickers"]
    api_key = get_api_key_from_state(state, "ALPHA_VANTAGE_API_KEY")

    macro_analysis: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Fetch macro indicators (shared across all tickers)
    # ------------------------------------------------------------------
    progress.update_status(agent_id, None, "Fetching economic indicators")

    gdp = _fetch_indicator("REAL_GDP", api_key)
    cpi = _fetch_indicator("CPI", api_key)
    unemployment = _fetch_indicator("UNEMPLOYMENT", api_key)
    fed_rate = _fetch_indicator("FEDERAL_FUNDS_RATE", api_key)
    treasury_10y = _fetch_indicator("TREASURY_YIELD", api_key, maturity="10year")
    treasury_2y = _fetch_indicator("TREASURY_YIELD", api_key, maturity="2year")

    # ------------------------------------------------------------------
    # Score macro environment
    # ------------------------------------------------------------------
    progress.update_status(agent_id, None, "Analyzing macro environment")

    gdp_score, gdp_detail = _score_gdp(gdp)
    cpi_score, cpi_detail = _score_cpi(cpi)
    unemployment_score, unemp_detail = _score_unemployment(unemployment)
    fed_score, fed_detail = _score_fed_rate(fed_rate)
    yield_score, yield_detail = _score_yield_curve(treasury_10y, treasury_2y)

    macro_weights = {
        "gdp": 0.25,
        "cpi": 0.20,
        "unemployment": 0.20,
        "fed_rate": 0.15,
        "yield_curve": 0.20,
    }
    macro_scores = {
        "gdp": gdp_score,
        "cpi": cpi_score,
        "unemployment": unemployment_score,
        "fed_rate": fed_score,
        "yield_curve": yield_score,
    }

    macro_weighted = sum(macro_scores[k] * macro_weights[k] for k in macro_scores)

    if macro_weighted > 0.6:
        macro_signal = "bullish"
    elif macro_weighted < 0.4:
        macro_signal = "bearish"
    else:
        macro_signal = "neutral"

    macro_reasoning = {
        "gdp": gdp_detail,
        "cpi": cpi_detail,
        "unemployment": unemp_detail,
        "fed_rate": fed_detail,
        "yield_curve": yield_detail,
        "macro_weighted_score": round(macro_weighted, 3),
        "macro_signal": macro_signal,
    }

    # ------------------------------------------------------------------
    # Per-ticker: blend macro with earnings data
    # ------------------------------------------------------------------
    for ticker in tickers:
        progress.update_status(agent_id, ticker, "Fetching earnings data")

        earnings_score, earnings_detail = _score_earnings(ticker, api_key)

        # Blend: 60% macro, 40% earnings
        blended = macro_weighted * 0.6 + earnings_score * 0.4

        if blended > 0.6:
            signal = "bullish"
        elif blended < 0.4:
            signal = "bearish"
        else:
            signal = "neutral"

        confidence = round(abs(blended - 0.5) * 200)  # 0-100 scale

        reasoning = {
            "macro_environment": macro_reasoning,
            "earnings": earnings_detail,
            "blended_score": round(blended, 3),
        }

        macro_analysis[ticker] = {
            "signal": signal,
            "confidence": confidence,
            "reasoning": reasoning,
        }

        progress.update_status(agent_id, ticker, "Done", analysis=json.dumps(reasoning, indent=4))

    # ------------------------------------------------------------------
    # Emit message
    # ------------------------------------------------------------------
    msg = HumanMessage(content=json.dumps(macro_analysis), name=agent_id)

    if state["metadata"].get("show_reasoning"):
        show_agent_reasoning(macro_analysis, "Macro-Economic Agent")

    state["data"]["analyst_signals"][agent_id] = macro_analysis
    progress.update_status(agent_id, None, "Done")

    return {"messages": [msg], "data": data}


# ======================================================================
# Helper: fetch a single economic indicator
# ======================================================================

def _fetch_indicator(function_name: str, api_key: str, **kwargs) -> list[dict] | None:
    """Fetch economic indicator, return list of {date, value} dicts or None."""
    try:
        indicator = get_economic_indicator(function_name, api_key=api_key, **kwargs)
        if indicator and indicator.data:
            return [{"date": p.date, "value": p.value} for p in indicator.data[:20]]
    except Exception:
        pass
    return None


# ======================================================================
# Scoring functions (each returns (score: float, detail: dict))
# Score is 0.0 (bearish) to 1.0 (bullish)
# ======================================================================

def _score_gdp(data: list[dict] | None) -> tuple[float, dict]:
    """Score GDP growth. Rising/positive GDP = bullish."""
    if not data or len(data) < 2:
        return 0.5, {"status": "no data", "score": 0.5}

    latest = data[0]["value"]
    prev = data[1]["value"]

    if latest is None or prev is None:
        return 0.5, {"status": "missing values", "score": 0.5}

    growth_rate = (latest - prev) / abs(prev) if prev != 0 else 0

    if growth_rate > 0.02:
        score = 0.8
    elif growth_rate > 0:
        score = 0.6
    elif growth_rate > -0.02:
        score = 0.4
    else:
        score = 0.2

    return score, {
        "latest_gdp": latest,
        "previous_gdp": prev,
        "growth_rate": round(growth_rate, 4),
        "score": score,
    }


def _score_cpi(data: list[dict] | None) -> tuple[float, dict]:
    """Score CPI. Moderate/declining inflation = bullish; high/rising = bearish."""
    if not data or len(data) < 2:
        return 0.5, {"status": "no data", "score": 0.5}

    latest = data[0]["value"]
    prev = data[1]["value"]

    if latest is None or prev is None:
        return 0.5, {"status": "missing values", "score": 0.5}

    # CPI is an index; compute month-over-month change
    mom_change = (latest - prev) / prev * 100 if prev != 0 else 0
    # Annualized
    annualized = mom_change * 12

    if annualized < 2.0:
        score = 0.8  # Low inflation, bullish
    elif annualized < 3.5:
        score = 0.6  # Moderate
    elif annualized < 5.0:
        score = 0.4  # Elevated
    else:
        score = 0.2  # High inflation, bearish

    return score, {
        "latest_cpi": latest,
        "mom_change_pct": round(mom_change, 3),
        "annualized_pct": round(annualized, 2),
        "score": score,
    }


def _score_unemployment(data: list[dict] | None) -> tuple[float, dict]:
    """Score unemployment. Low/declining = bullish; high/rising = bearish."""
    if not data or len(data) < 2:
        return 0.5, {"status": "no data", "score": 0.5}

    latest = data[0]["value"]
    prev = data[1]["value"]

    if latest is None or prev is None:
        return 0.5, {"status": "missing values", "score": 0.5}

    trend = latest - prev  # negative = improving

    if latest < 4.0:
        score = 0.8
    elif latest < 5.0:
        score = 0.6
    elif latest < 6.5:
        score = 0.4
    else:
        score = 0.2

    # Adjust for trend
    if trend < -0.2:
        score = min(score + 0.1, 1.0)
    elif trend > 0.2:
        score = max(score - 0.1, 0.0)

    return score, {
        "latest_rate": latest,
        "previous_rate": prev,
        "trend": round(trend, 2),
        "score": round(score, 2),
    }


def _score_fed_rate(data: list[dict] | None) -> tuple[float, dict]:
    """Score fed funds rate. Stable/declining = bullish; rapidly rising = bearish."""
    if not data or len(data) < 2:
        return 0.5, {"status": "no data", "score": 0.5}

    latest = data[0]["value"]
    prev = data[1]["value"]

    if latest is None or prev is None:
        return 0.5, {"status": "missing values", "score": 0.5}

    change = latest - prev

    if change < -0.25:
        score = 0.85  # Rate cuts, very bullish
    elif change < 0:
        score = 0.7   # Slight easing
    elif change == 0:
        score = 0.55  # Stable
    elif change < 0.25:
        score = 0.4   # Slight tightening
    else:
        score = 0.2   # Aggressive tightening

    return score, {
        "latest_rate": latest,
        "previous_rate": prev,
        "change": round(change, 3),
        "score": score,
    }


def _score_yield_curve(t10y: list[dict] | None, t2y: list[dict] | None) -> tuple[float, dict]:
    """Score yield curve. Normal spread = bullish; inverted = bearish."""
    if not t10y or not t2y:
        return 0.5, {"status": "no data", "score": 0.5}

    y10 = t10y[0]["value"]
    y2 = t2y[0]["value"]

    if y10 is None or y2 is None:
        return 0.5, {"status": "missing values", "score": 0.5}

    spread = y10 - y2

    if spread > 1.0:
        score = 0.8   # Healthy normal curve
    elif spread > 0.25:
        score = 0.65  # Moderately normal
    elif spread > 0:
        score = 0.5   # Flat
    elif spread > -0.5:
        score = 0.35  # Mildly inverted
    else:
        score = 0.15  # Deeply inverted, recession signal

    return score, {
        "treasury_10y": y10,
        "treasury_2y": y2,
        "spread": round(spread, 3),
        "score": score,
    }


def _score_earnings(ticker: str, api_key: str) -> tuple[float, dict]:
    """Score recent earnings surprises for a ticker."""
    try:
        earnings = get_earnings(ticker, api_key=api_key)
    except Exception:
        earnings = None

    if not earnings:
        return 0.5, {"status": "no earnings data", "score": 0.5}

    # Look at last 4 quarters
    recent = earnings[:4]
    beats = 0
    misses = 0
    total_surprise_pct = 0.0
    count = 0

    for e in recent:
        if e.surprise_percentage is not None:
            count += 1
            total_surprise_pct += e.surprise_percentage
            if e.surprise_percentage > 0:
                beats += 1
            elif e.surprise_percentage < 0:
                misses += 1

    if count == 0:
        return 0.5, {"status": "no surprise data", "score": 0.5}

    avg_surprise = total_surprise_pct / count
    beat_ratio = beats / count

    if beat_ratio >= 0.75 and avg_surprise > 5:
        score = 0.9
    elif beat_ratio >= 0.5 and avg_surprise > 0:
        score = 0.7
    elif beat_ratio >= 0.5:
        score = 0.55
    elif avg_surprise < -5:
        score = 0.2
    else:
        score = 0.4

    return score, {
        "quarters_analyzed": count,
        "beats": beats,
        "misses": misses,
        "avg_surprise_pct": round(avg_surprise, 2),
        "beat_ratio": round(beat_ratio, 2),
        "score": score,
    }
