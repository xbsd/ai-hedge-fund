"""
Alpha Vantage API integration for the AI Hedge Fund.

Provides the same function signatures as the original financialdatasets.ai integration,
plus new functions leveraging Alpha Vantage's additional capabilities (technical indicators,
earnings data, economic indicators).
"""

import datetime
import os
import threading
import time

import pandas as pd
import requests

from src.data.cache import get_cache
from src.data.models import (
    CompanyFacts,
    CompanyFactsResponse,
    CompanyNews,
    EarningsData,
    EconomicIndicator,
    EconomicIndicatorPoint,
    FinancialMetrics,
    InsiderTrade,
    LineItem,
    Price,
    TechnicalIndicatorPoint,
)

# Global cache instance
_cache = get_cache()

# Alpha Vantage base URL
AV_BASE_URL = "https://www.alphavantage.co/query"

# Rate limiter: Alpha Vantage allows 5 requests/min (free) or 75/min (premium)
_rate_lock = threading.Lock()
_request_timestamps: list[float] = []
_RATE_LIMIT_PER_MINUTE = int(os.environ.get("ALPHA_VANTAGE_RATE_LIMIT", "75"))


def _safe_float(value) -> float | None:
    """Safely convert an Alpha Vantage string value to float. Returns None for 'None' or invalid."""
    if value is None or value == "None" or value == "-":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _safe_int(value) -> int | None:
    """Safely convert an Alpha Vantage string value to int."""
    f = _safe_float(value)
    if f is None:
        return None
    return int(f)


def _rate_limit():
    """Enforce per-minute rate limiting for Alpha Vantage API calls."""
    with _rate_lock:
        now = time.time()
        # Remove timestamps older than 60 seconds
        while _request_timestamps and _request_timestamps[0] < now - 60:
            _request_timestamps.pop(0)

        if len(_request_timestamps) >= _RATE_LIMIT_PER_MINUTE:
            # Wait until the oldest request in the window expires
            wait_time = 60 - (now - _request_timestamps[0]) + 0.1
            if wait_time > 0:
                print(f"Alpha Vantage rate limit reached ({_RATE_LIMIT_PER_MINUTE}/min). Waiting {wait_time:.1f}s...")
                time.sleep(wait_time)

        _request_timestamps.append(time.time())


def _make_api_request(url: str, headers: dict = None, method: str = "GET", json_data: dict = None, max_retries: int = 3) -> requests.Response:
    """
    Make an API request with rate limiting and retry logic.

    Args:
        url: The URL to request
        headers: Headers to include in the request
        method: HTTP method (GET or POST)
        json_data: JSON data for POST requests
        max_retries: Maximum number of retries (default: 3)

    Returns:
        requests.Response: The response object
    """
    if headers is None:
        headers = {}

    for attempt in range(max_retries + 1):
        _rate_limit()

        if method.upper() == "POST":
            response = requests.post(url, headers=headers, json=json_data)
        else:
            response = requests.get(url, headers=headers, params=None)

        if response.status_code == 429 and attempt < max_retries:
            delay = 60 + (30 * attempt)
            print(f"Rate limited (429). Attempt {attempt + 1}/{max_retries + 1}. Waiting {delay}s before retrying...")
            time.sleep(delay)
            continue

        return response


def _get_api_key(api_key: str = None) -> str:
    """Get the Alpha Vantage API key from parameter or environment."""
    return api_key or os.environ.get("ALPHA_VANTAGE_API_KEY", "")


def _av_request(function: str, api_key: str = None, **params) -> dict | None:
    """Make a request to the Alpha Vantage API and return parsed JSON."""
    key = _get_api_key(api_key)
    if not key:
        print("Warning: ALPHA_VANTAGE_API_KEY not set")
        return None

    query_params = {"function": function, "apikey": key}
    query_params.update(params)

    # Build URL with query params
    param_str = "&".join(f"{k}={v}" for k, v in query_params.items())
    url = f"{AV_BASE_URL}?{param_str}"

    response = _make_api_request(url)
    if response.status_code != 200:
        print(f"Alpha Vantage API error: {response.status_code}")
        return None

    data = response.json()

    # Check for Alpha Vantage error messages
    if "Error Message" in data:
        print(f"Alpha Vantage error: {data['Error Message']}")
        return None
    if "Note" in data and "call frequency" in data.get("Note", "").lower():
        print(f"Alpha Vantage rate limit note: {data['Note']}")
        return None
    if "Information" in data and "rate limit" in data.get("Information", "").lower():
        print(f"Alpha Vantage info: {data['Information']}")
        return None

    return data


# ===========================================================================
# Core functions (same signatures as original financialdatasets.ai API)
# ===========================================================================


def get_prices(ticker: str, start_date: str, end_date: str, api_key: str = None) -> list[Price]:
    """Fetch daily OHLCV price data from Alpha Vantage."""
    cache_key = f"{ticker}_{start_date}_{end_date}"

    if cached_data := _cache.get_prices(cache_key):
        return [Price(**price) for price in cached_data]

    data = _av_request("TIME_SERIES_DAILY", api_key=api_key, symbol=ticker, outputsize="full")
    if not data:
        return []

    time_series = data.get("Time Series (Daily)", {})
    if not time_series:
        return []

    prices = []
    for date_str, values in sorted(time_series.items()):
        # Filter by date range
        if start_date <= date_str <= end_date:
            price = Price(
                open=float(values["1. open"]),
                high=float(values["2. high"]),
                low=float(values["3. low"]),
                close=float(values["4. close"]),
                volume=int(float(values["5. volume"])),
                time=date_str,
            )
            prices.append(price)

    if not prices:
        return []

    _cache.set_prices(cache_key, [p.model_dump() for p in prices])
    return prices


def _fetch_company_overview(ticker: str, api_key: str = None) -> dict | None:
    """Fetch and cache company overview from Alpha Vantage."""
    if cached := _cache.get_company_overview(ticker):
        return cached

    data = _av_request("OVERVIEW", api_key=api_key, symbol=ticker)
    if not data or "Symbol" not in data:
        return None

    _cache.set_company_overview(ticker, data)
    return data


def _fetch_financial_statements(ticker: str, api_key: str = None) -> dict | None:
    """Fetch and cache all three financial statements (income, balance sheet, cash flow)."""
    cache_key = f"{ticker}_statements"
    if cached := _cache.get_financial_statements(cache_key):
        return cached

    income = _av_request("INCOME_STATEMENT", api_key=api_key, symbol=ticker)
    balance = _av_request("BALANCE_SHEET", api_key=api_key, symbol=ticker)
    cashflow = _av_request("CASH_FLOW", api_key=api_key, symbol=ticker)

    if not income or not balance or not cashflow:
        return None

    result = {
        "income_annual": income.get("annualReports", []),
        "income_quarterly": income.get("quarterlyReports", []),
        "balance_annual": balance.get("annualReports", []),
        "balance_quarterly": balance.get("quarterlyReports", []),
        "cashflow_annual": cashflow.get("annualReports", []),
        "cashflow_quarterly": cashflow.get("quarterlyReports", []),
    }

    _cache.set_financial_statements(cache_key, result)
    return result


def _merge_statement_reports(income_reports: list, balance_reports: list, cashflow_reports: list) -> list[dict]:
    """Merge income, balance sheet, and cash flow reports by fiscal date."""
    # Index by fiscal date
    income_by_date = {r["fiscalDateEnding"]: r for r in income_reports}
    balance_by_date = {r["fiscalDateEnding"]: r for r in balance_reports}
    cashflow_by_date = {r["fiscalDateEnding"]: r for r in cashflow_reports}

    all_dates = sorted(
        set(income_by_date.keys()) | set(balance_by_date.keys()) | set(cashflow_by_date.keys()),
        reverse=True,
    )

    merged = []
    for date in all_dates:
        entry = {"fiscalDateEnding": date}
        if date in income_by_date:
            entry["income"] = income_by_date[date]
        if date in balance_by_date:
            entry["balance"] = balance_by_date[date]
        if date in cashflow_by_date:
            entry["cashflow"] = cashflow_by_date[date]
        merged.append(entry)

    return merged


def _compute_metrics_from_statements(ticker: str, merged_report: dict, prev_report: dict | None, overview: dict | None) -> FinancialMetrics:
    """Compute a FinancialMetrics object from merged financial statement data."""
    inc = merged_report.get("income", {})
    bal = merged_report.get("balance", {})
    cf = merged_report.get("cashflow", {})
    prev_inc = prev_report.get("income", {}) if prev_report else {}
    prev_bal = prev_report.get("balance", {}) if prev_report else {}
    prev_cf = prev_report.get("cashflow", {}) if prev_report else {}

    fiscal_date = merged_report["fiscalDateEnding"]
    currency = inc.get("reportedCurrency") or bal.get("reportedCurrency") or "USD"

    # Extract raw values
    revenue = _safe_float(inc.get("totalRevenue"))
    gross_profit = _safe_float(inc.get("grossProfit"))
    operating_income = _safe_float(inc.get("operatingIncome"))
    net_income = _safe_float(inc.get("netIncome"))
    ebit = _safe_float(inc.get("ebit"))
    ebitda = _safe_float(inc.get("ebitda"))
    interest_expense = _safe_float(inc.get("interestExpense"))

    total_assets = _safe_float(bal.get("totalAssets"))
    total_liabilities = _safe_float(bal.get("totalLiabilities"))
    shareholder_equity = _safe_float(bal.get("totalShareholderEquity"))
    total_current_assets = _safe_float(bal.get("totalCurrentAssets"))
    total_current_liabilities = _safe_float(bal.get("totalCurrentLiabilities"))
    cash = _safe_float(bal.get("cashAndCashEquivalentsAtCarryingValue"))
    short_term_investments = _safe_float(bal.get("shortTermInvestments"))
    inventory = _safe_float(bal.get("inventory"))
    total_debt = _safe_float(bal.get("shortLongTermDebtTotal"))
    shares_outstanding = _safe_float(bal.get("commonStockSharesOutstanding"))

    operating_cashflow = _safe_float(cf.get("operatingCashflow"))
    capex = _safe_float(cf.get("capitalExpenditures"))
    dividends = _safe_float(cf.get("dividendPayout"))

    # Previous period values for growth calculations
    prev_revenue = _safe_float(prev_inc.get("totalRevenue"))
    prev_net_income = _safe_float(prev_inc.get("netIncome"))
    prev_ebitda = _safe_float(prev_inc.get("ebitda"))
    prev_operating_income = _safe_float(prev_inc.get("operatingIncome"))
    prev_shareholder_equity = _safe_float(prev_bal.get("totalShareholderEquity"))
    prev_shares = _safe_float(prev_bal.get("commonStockSharesOutstanding"))
    prev_cashflow = _safe_float(prev_cf.get("operatingCashflow"))
    prev_capex = _safe_float(prev_cf.get("capitalExpenditures"))

    # Compute free cash flow
    free_cash_flow = None
    if operating_cashflow is not None and capex is not None:
        free_cash_flow = operating_cashflow - abs(capex)

    prev_fcf = None
    if prev_cashflow is not None and prev_capex is not None:
        prev_fcf = prev_cashflow - abs(prev_capex)

    # Use overview for market cap if available, otherwise estimate
    market_cap = _safe_float(overview.get("MarketCapitalization")) if overview else None
    enterprise_value = None
    if market_cap is not None:
        ev_debt = total_debt or 0
        ev_cash = cash or 0
        enterprise_value = market_cap + ev_debt - ev_cash

    # Compute ratios
    pe_ratio = _safe_float(overview.get("PERatio")) if overview else None
    pb_ratio = _safe_float(overview.get("PriceToBookRatio")) if overview else None
    ps_ratio = _safe_float(overview.get("PriceToSalesRatioTTM")) if overview else None
    ev_ebitda = _safe_float(overview.get("EVToEBITDA")) if overview else None
    ev_revenue = _safe_float(overview.get("EVToRevenue")) if overview else None
    peg_ratio = _safe_float(overview.get("PEGRatio")) if overview else None

    # Margins
    gross_margin = (gross_profit / revenue) if (gross_profit and revenue and revenue != 0) else None
    operating_margin = (operating_income / revenue) if (operating_income and revenue and revenue != 0) else None
    net_margin = (net_income / revenue) if (net_income and revenue and revenue != 0) else None

    # Returns
    roe = (net_income / shareholder_equity) if (net_income and shareholder_equity and shareholder_equity != 0) else None
    roa = (net_income / total_assets) if (net_income and total_assets and total_assets != 0) else None
    roic = None
    if net_income and total_debt is not None and shareholder_equity is not None:
        invested_capital = (total_debt or 0) + (shareholder_equity or 0)
        if invested_capital != 0:
            roic = net_income / invested_capital

    # Efficiency
    asset_turnover = (revenue / total_assets) if (revenue and total_assets and total_assets != 0) else None
    inventory_turnover = None
    if revenue and inventory and inventory != 0:
        cost_of_revenue = _safe_float(inc.get("costOfRevenue"))
        if cost_of_revenue and cost_of_revenue != 0:
            inventory_turnover = cost_of_revenue / inventory

    receivables = _safe_float(bal.get("currentNetReceivables"))
    receivables_turnover = (revenue / receivables) if (revenue and receivables and receivables != 0) else None
    dso = (365 / receivables_turnover) if (receivables_turnover and receivables_turnover != 0) else None
    days_inventory = (365 / inventory_turnover) if (inventory_turnover and inventory_turnover != 0) else None
    operating_cycle = None
    if dso is not None and days_inventory is not None:
        operating_cycle = dso + days_inventory

    working_capital = None
    if total_current_assets is not None and total_current_liabilities is not None:
        working_capital = total_current_assets - total_current_liabilities
    wc_turnover = (revenue / working_capital) if (revenue and working_capital and working_capital != 0) else None

    # Liquidity
    current_ratio = (total_current_assets / total_current_liabilities) if (total_current_assets and total_current_liabilities and total_current_liabilities != 0) else None
    quick_assets = (total_current_assets or 0) - (inventory or 0)
    quick_ratio = (quick_assets / total_current_liabilities) if (total_current_liabilities and total_current_liabilities != 0 and quick_assets) else None
    cash_ratio = (cash / total_current_liabilities) if (cash and total_current_liabilities and total_current_liabilities != 0) else None
    ocf_ratio = (operating_cashflow / total_current_liabilities) if (operating_cashflow and total_current_liabilities and total_current_liabilities != 0) else None

    # Leverage
    d_to_e = (total_debt / shareholder_equity) if (total_debt and shareholder_equity and shareholder_equity != 0) else None
    d_to_a = (total_debt / total_assets) if (total_debt and total_assets and total_assets != 0) else None
    interest_cov = (ebit / interest_expense) if (ebit and interest_expense and interest_expense != 0) else None

    # Growth metrics
    def _growth(current, previous):
        if current is not None and previous is not None and previous != 0:
            return (current - previous) / abs(previous)
        return None

    revenue_growth = _growth(revenue, prev_revenue)
    earnings_growth = _growth(net_income, prev_net_income)
    ebitda_growth = _growth(ebitda, prev_ebitda)
    operating_income_growth = _growth(operating_income, prev_operating_income)
    fcf_growth = _growth(free_cash_flow, prev_fcf)

    book_value_growth = None
    if shareholder_equity and shares_outstanding and prev_shareholder_equity and prev_shares:
        bvps_curr = shareholder_equity / shares_outstanding
        bvps_prev = prev_shareholder_equity / prev_shares
        if bvps_prev != 0:
            book_value_growth = (bvps_curr - bvps_prev) / abs(bvps_prev)

    eps = (net_income / shares_outstanding) if (net_income and shares_outstanding and shares_outstanding != 0) else None
    prev_eps = (prev_net_income / prev_shares) if (prev_net_income and prev_shares and prev_shares != 0) else None
    eps_growth = _growth(eps, prev_eps)

    bvps = (shareholder_equity / shares_outstanding) if (shareholder_equity and shares_outstanding and shares_outstanding != 0) else None
    fcf_per_share = (free_cash_flow / shares_outstanding) if (free_cash_flow and shares_outstanding and shares_outstanding != 0) else None

    # Payout ratio
    payout_ratio = None
    if dividends and net_income and net_income != 0:
        payout_ratio = abs(dividends) / abs(net_income)

    # FCF yield
    fcf_yield = None
    if free_cash_flow and market_cap and market_cap != 0:
        fcf_yield = free_cash_flow / market_cap

    return FinancialMetrics(
        ticker=ticker,
        report_period=fiscal_date,
        period="annual",
        currency=currency,
        market_cap=market_cap,
        enterprise_value=enterprise_value,
        price_to_earnings_ratio=pe_ratio,
        price_to_book_ratio=pb_ratio,
        price_to_sales_ratio=ps_ratio,
        enterprise_value_to_ebitda_ratio=ev_ebitda,
        enterprise_value_to_revenue_ratio=ev_revenue,
        free_cash_flow_yield=fcf_yield,
        peg_ratio=peg_ratio,
        gross_margin=gross_margin,
        operating_margin=operating_margin,
        net_margin=net_margin,
        return_on_equity=roe,
        return_on_assets=roa,
        return_on_invested_capital=roic,
        asset_turnover=asset_turnover,
        inventory_turnover=inventory_turnover,
        receivables_turnover=receivables_turnover,
        days_sales_outstanding=dso,
        operating_cycle=operating_cycle,
        working_capital_turnover=wc_turnover,
        current_ratio=current_ratio,
        quick_ratio=quick_ratio,
        cash_ratio=cash_ratio,
        operating_cash_flow_ratio=ocf_ratio,
        debt_to_equity=d_to_e,
        debt_to_assets=d_to_a,
        interest_coverage=interest_cov,
        revenue_growth=revenue_growth,
        earnings_growth=earnings_growth,
        book_value_growth=book_value_growth,
        earnings_per_share_growth=eps_growth,
        free_cash_flow_growth=fcf_growth,
        operating_income_growth=operating_income_growth,
        ebitda_growth=ebitda_growth,
        payout_ratio=payout_ratio,
        earnings_per_share=eps,
        book_value_per_share=bvps,
        free_cash_flow_per_share=fcf_per_share,
    )


def _compute_ttm_metrics_from_overview(ticker: str, overview: dict) -> FinancialMetrics:
    """Build a FinancialMetrics from COMPANY_OVERVIEW data (TTM/latest quarter)."""
    latest_quarter = overview.get("LatestQuarter", datetime.datetime.now().strftime("%Y-%m-%d"))
    currency = overview.get("Currency", "USD")

    market_cap = _safe_float(overview.get("MarketCapitalization"))
    ebitda_val = _safe_float(overview.get("EBITDA"))
    ev_ebitda = _safe_float(overview.get("EVToEBITDA"))
    ev_revenue = _safe_float(overview.get("EVToRevenue"))

    enterprise_value = None
    if ev_ebitda and ebitda_val:
        enterprise_value = ev_ebitda * ebitda_val
    elif ev_revenue:
        rev = _safe_float(overview.get("RevenueTTM"))
        if rev:
            enterprise_value = ev_revenue * rev

    eps = _safe_float(overview.get("EPS"))
    bvps = _safe_float(overview.get("BookValue"))
    shares = _safe_float(overview.get("SharesOutstanding"))
    fcf_per_share = None
    fcf_yield = None

    revenue_ttm = _safe_float(overview.get("RevenueTTM"))
    gross_profit_ttm = _safe_float(overview.get("GrossProfitTTM"))
    gross_margin = (gross_profit_ttm / revenue_ttm) if (gross_profit_ttm and revenue_ttm and revenue_ttm != 0) else None

    return FinancialMetrics(
        ticker=ticker,
        report_period=latest_quarter,
        period="ttm",
        currency=currency,
        market_cap=market_cap,
        enterprise_value=enterprise_value,
        price_to_earnings_ratio=_safe_float(overview.get("PERatio")),
        price_to_book_ratio=_safe_float(overview.get("PriceToBookRatio")),
        price_to_sales_ratio=_safe_float(overview.get("PriceToSalesRatioTTM")),
        enterprise_value_to_ebitda_ratio=_safe_float(overview.get("EVToEBITDA")),
        enterprise_value_to_revenue_ratio=_safe_float(overview.get("EVToRevenue")),
        free_cash_flow_yield=fcf_yield,
        peg_ratio=_safe_float(overview.get("PEGRatio")),
        gross_margin=gross_margin,
        operating_margin=_safe_float(overview.get("OperatingMarginTTM")),
        net_margin=_safe_float(overview.get("ProfitMargin")),
        return_on_equity=_safe_float(overview.get("ReturnOnEquityTTM")),
        return_on_assets=_safe_float(overview.get("ReturnOnAssetsTTM")),
        return_on_invested_capital=None,
        asset_turnover=None,
        inventory_turnover=None,
        receivables_turnover=None,
        days_sales_outstanding=None,
        operating_cycle=None,
        working_capital_turnover=None,
        current_ratio=None,
        quick_ratio=None,
        cash_ratio=None,
        operating_cash_flow_ratio=None,
        debt_to_equity=None,
        debt_to_assets=None,
        interest_coverage=None,
        revenue_growth=_safe_float(overview.get("QuarterlyRevenueGrowthYOY")),
        earnings_growth=_safe_float(overview.get("QuarterlyEarningsGrowthYOY")),
        book_value_growth=None,
        earnings_per_share_growth=None,
        free_cash_flow_growth=None,
        operating_income_growth=None,
        ebitda_growth=None,
        payout_ratio=_safe_float(overview.get("PayoutRatio")) if "PayoutRatio" in overview else None,
        earnings_per_share=eps,
        book_value_per_share=bvps,
        free_cash_flow_per_share=fcf_per_share,
    )


def get_financial_metrics(
    ticker: str,
    end_date: str,
    period: str = "ttm",
    limit: int = 10,
    api_key: str = None,
) -> list[FinancialMetrics]:
    """Fetch financial metrics from Alpha Vantage."""
    cache_key = f"{ticker}_{period}_{end_date}_{limit}"

    if cached_data := _cache.get_financial_metrics(cache_key):
        return [FinancialMetrics(**metric) for metric in cached_data]

    overview = _fetch_company_overview(ticker, api_key=api_key)

    if period == "ttm" and limit <= 1:
        # For a single TTM request, company overview suffices
        if not overview:
            return []
        metrics = [_compute_ttm_metrics_from_overview(ticker, overview)]
    else:
        # Need historical data from financial statements
        statements = _fetch_financial_statements(ticker, api_key=api_key)
        if not statements:
            # Fall back to overview only
            if overview:
                return [_compute_ttm_metrics_from_overview(ticker, overview)]
            return []

        if period == "quarterly":
            income_reports = statements["income_quarterly"]
            balance_reports = statements["balance_quarterly"]
            cashflow_reports = statements["cashflow_quarterly"]
        else:
            income_reports = statements["income_annual"]
            balance_reports = statements["balance_annual"]
            cashflow_reports = statements["cashflow_annual"]

        merged = _merge_statement_reports(income_reports, balance_reports, cashflow_reports)

        # Filter by end_date
        merged = [m for m in merged if m["fiscalDateEnding"] <= end_date]

        metrics = []
        for i, report in enumerate(merged[:limit]):
            prev_report = merged[i + 1] if i + 1 < len(merged) else None
            fm = _compute_metrics_from_statements(ticker, report, prev_report, overview)
            fm.period = period if period != "ttm" else "annual"
            metrics.append(fm)

        # For TTM with limit > 1, prepend overview-based TTM if available
        if period == "ttm" and overview:
            ttm_metric = _compute_ttm_metrics_from_overview(ticker, overview)
            # Enrich TTM with computed values from statements if available
            if metrics:
                latest = metrics[0]
                # Copy computed ratios that overview doesn't have
                for field in ["current_ratio", "quick_ratio", "cash_ratio", "debt_to_equity",
                              "debt_to_assets", "interest_coverage", "return_on_invested_capital",
                              "asset_turnover", "inventory_turnover", "receivables_turnover",
                              "days_sales_outstanding", "operating_cycle", "working_capital_turnover",
                              "operating_cash_flow_ratio", "free_cash_flow_yield", "free_cash_flow_growth",
                              "book_value_growth", "earnings_per_share_growth", "operating_income_growth",
                              "ebitda_growth", "payout_ratio", "free_cash_flow_per_share"]:
                    if getattr(ttm_metric, field) is None and getattr(latest, field) is not None:
                        setattr(ttm_metric, field, getattr(latest, field))
            metrics.insert(0, ttm_metric)
            metrics = metrics[:limit]

    if not metrics:
        return []

    _cache.set_financial_metrics(cache_key, [m.model_dump() for m in metrics])
    return metrics


# Mapping from line item names used in the codebase to Alpha Vantage field paths
_LINE_ITEM_MAP = {
    # Income statement
    "revenue": ("income", "totalRevenue"),
    "gross_profit": ("income", "grossProfit"),
    "operating_income": ("income", "operatingIncome"),
    "net_income": ("income", "netIncome"),
    "ebit": ("income", "ebit"),
    "ebitda": ("income", "ebitda"),
    "interest_expense": ("income", "interestExpense"),
    "depreciation_and_amortization": ("income", "depreciationAndAmortization"),
    "cost_of_revenue": ("income", "costOfRevenue"),
    "research_and_development": ("income", "researchAndDevelopment"),
    "selling_general_and_administrative": ("income", "sellingGeneralAndAdministrative"),
    "income_tax_expense": ("income", "incomeTaxExpense"),
    # Balance sheet
    "total_assets": ("balance", "totalAssets"),
    "total_liabilities": ("balance", "totalLiabilities"),
    "shareholders_equity": ("balance", "totalShareholderEquity"),
    "total_current_assets": ("balance", "totalCurrentAssets"),
    "total_current_liabilities": ("balance", "totalCurrentLiabilities"),
    "cash_and_equivalents": ("balance", "cashAndCashEquivalentsAtCarryingValue"),
    "total_debt": ("balance", "shortLongTermDebtTotal"),
    "long_term_debt": ("balance", "longTermDebt"),
    "short_term_debt": ("balance", "shortTermDebt"),
    "outstanding_shares": ("balance", "commonStockSharesOutstanding"),
    "inventory": ("balance", "inventory"),
    "net_receivables": ("balance", "currentNetReceivables"),
    "goodwill": ("balance", "goodwill"),
    "intangible_assets": ("balance", "intangibleAssets"),
    "retained_earnings": ("balance", "retainedEarnings"),
    "property_plant_equipment": ("balance", "propertyPlantEquipment"),
    # Cash flow
    "operating_cash_flow": ("cashflow", "operatingCashflow"),
    "capital_expenditure": ("cashflow", "capitalExpenditures"),
    "dividends_and_other_cash_distributions": ("cashflow", "dividendPayout"),
    "dividend_payout": ("cashflow", "dividendPayout"),
    "change_in_cash": ("cashflow", "changeInCashAndCashEquivalents"),
    "payments_for_repurchase_of_common_stock": ("cashflow", "paymentsForRepurchaseOfCommonStock"),
    "proceeds_from_issuance_of_common_stock": ("cashflow", "proceedsFromIssuanceOfCommonStock"),
}

# Computed line items that need special handling
_COMPUTED_LINE_ITEMS = {
    "free_cash_flow": lambda r: _compute_fcf(r),
    "working_capital": lambda r: _compute_working_capital(r),
    "gross_margin": lambda r: _compute_ratio(r, ("income", "grossProfit"), ("income", "totalRevenue")),
    "operating_margin": lambda r: _compute_ratio(r, ("income", "operatingIncome"), ("income", "totalRevenue")),
    "earnings_per_share": lambda r: _compute_ratio(r, ("income", "netIncome"), ("balance", "commonStockSharesOutstanding")),
    "issuance_or_purchase_of_equity_shares": lambda r: _compute_equity_issuance(r),
}


def _compute_fcf(report: dict) -> float | None:
    ocf = _safe_float(report.get("cashflow", {}).get("operatingCashflow"))
    capex = _safe_float(report.get("cashflow", {}).get("capitalExpenditures"))
    if ocf is not None and capex is not None:
        return ocf - abs(capex)
    return None


def _compute_working_capital(report: dict) -> float | None:
    ca = _safe_float(report.get("balance", {}).get("totalCurrentAssets"))
    cl = _safe_float(report.get("balance", {}).get("totalCurrentLiabilities"))
    if ca is not None and cl is not None:
        return ca - cl
    return None


def _compute_ratio(report: dict, numerator_path: tuple, denominator_path: tuple) -> float | None:
    num = _safe_float(report.get(numerator_path[0], {}).get(numerator_path[1]))
    den = _safe_float(report.get(denominator_path[0], {}).get(denominator_path[1]))
    if num is not None and den is not None and den != 0:
        return num / den
    return None


def _compute_equity_issuance(report: dict) -> float | None:
    proceeds = _safe_float(report.get("cashflow", {}).get("proceedsFromIssuanceOfCommonStock")) or 0
    repurchases = _safe_float(report.get("cashflow", {}).get("paymentsForRepurchaseOfCommonStock")) or 0
    return proceeds - repurchases


def search_line_items(
    ticker: str,
    line_items: list[str],
    end_date: str,
    period: str = "ttm",
    limit: int = 10,
    api_key: str = None,
) -> list[LineItem]:
    """Fetch financial line items by combining Alpha Vantage financial statements."""
    statements = _fetch_financial_statements(ticker, api_key=api_key)
    if not statements:
        return []

    # Select annual or quarterly reports
    use_period = "annual" if period in ("ttm", "annual") else "quarterly"
    income_reports = statements[f"income_{use_period}"]
    balance_reports = statements[f"balance_{use_period}"]
    cashflow_reports = statements[f"cashflow_{use_period}"]

    merged = _merge_statement_reports(income_reports, balance_reports, cashflow_reports)

    # Filter by end_date
    merged = [m for m in merged if m["fiscalDateEnding"] <= end_date]

    results = []
    for report in merged[:limit]:
        fiscal_date = report["fiscalDateEnding"]
        currency = (report.get("income", {}).get("reportedCurrency") or
                    report.get("balance", {}).get("reportedCurrency") or "USD")

        item_data = {
            "ticker": ticker,
            "report_period": fiscal_date,
            "period": period,
            "currency": currency,
        }

        for li_name in line_items:
            if li_name in _COMPUTED_LINE_ITEMS:
                item_data[li_name] = _COMPUTED_LINE_ITEMS[li_name](report)
            elif li_name in _LINE_ITEM_MAP:
                section, field = _LINE_ITEM_MAP[li_name]
                item_data[li_name] = _safe_float(report.get(section, {}).get(field))
            else:
                # Try to find the field in any section
                value = None
                for section_name in ("income", "balance", "cashflow"):
                    section_data = report.get(section_name, {})
                    if li_name in section_data:
                        value = _safe_float(section_data[li_name])
                        break
                item_data[li_name] = value

        results.append(LineItem(**item_data))

    return results


def get_insider_trades(
    ticker: str,
    end_date: str,
    start_date: str | None = None,
    limit: int = 1000,
    api_key: str = None,
) -> list[InsiderTrade]:
    """Fetch insider trades from Alpha Vantage."""
    cache_key = f"{ticker}_{start_date or 'none'}_{end_date}_{limit}"

    if cached_data := _cache.get_insider_trades(cache_key):
        return [InsiderTrade(**trade) for trade in cached_data]

    data = _av_request("INSIDER_TRANSACTIONS", api_key=api_key, symbol=ticker)
    if not data:
        return []

    raw_trades = data.get("data", [])
    if not raw_trades:
        return []

    trades = []
    for t in raw_trades:
        trade_date = t.get("transaction_date", "")
        if not trade_date:
            continue

        # Filter by date range
        if trade_date > end_date:
            continue
        if start_date and trade_date < start_date:
            continue

        shares = _safe_float(t.get("shares"))
        price = _safe_float(t.get("share_price"))
        is_disposal = t.get("acquisition_or_disposal", "").upper() == "D"

        # For disposals, make shares negative (matching original API convention)
        if is_disposal and shares is not None:
            shares = -abs(shares)

        transaction_value = None
        if shares is not None and price is not None:
            transaction_value = shares * price

        trade = InsiderTrade(
            ticker=ticker,
            issuer=None,
            name=t.get("executive"),
            title=t.get("executive_title"),
            is_board_director=None,
            transaction_date=trade_date,
            transaction_shares=shares,
            transaction_price_per_share=price,
            transaction_value=transaction_value,
            shares_owned_before_transaction=None,
            shares_owned_after_transaction=None,
            security_title=t.get("security_type"),
            filing_date=trade_date,  # Alpha Vantage uses transaction_date as filing_date
        )
        trades.append(trade)

    # Sort by date descending and limit
    trades.sort(key=lambda x: x.transaction_date or "", reverse=True)
    trades = trades[:limit]

    if not trades:
        return []

    _cache.set_insider_trades(cache_key, [trade.model_dump() for trade in trades])
    return trades


def get_company_news(
    ticker: str,
    end_date: str,
    start_date: str | None = None,
    limit: int = 1000,
    api_key: str = None,
) -> list[CompanyNews]:
    """Fetch company news with sentiment from Alpha Vantage."""
    cache_key = f"{ticker}_{start_date or 'none'}_{end_date}_{limit}"

    if cached_data := _cache.get_company_news(cache_key):
        return [CompanyNews(**news) for news in cached_data]

    params = {"tickers": ticker, "sort": "LATEST", "limit": min(limit, 1000)}
    if start_date:
        params["time_from"] = start_date.replace("-", "") + "T0000"
    if end_date:
        params["time_to"] = end_date.replace("-", "") + "T2359"

    data = _av_request("NEWS_SENTIMENT", api_key=api_key, **params)
    if not data:
        return []

    feed = data.get("feed", [])
    if not feed:
        return []

    news_list = []
    for article in feed:
        # Parse time_published to date string
        time_published = article.get("time_published", "")
        if time_published:
            # Format: 20250130T120000 -> 2025-01-30
            date_str = f"{time_published[:4]}-{time_published[4:6]}-{time_published[6:8]}"
        else:
            continue

        # Filter by date range
        if date_str > end_date:
            continue
        if start_date and date_str < start_date:
            continue

        # Get ticker-specific sentiment
        sentiment_label = None
        sentiment_score = None
        relevance_score = None
        ticker_sentiments = article.get("ticker_sentiment", [])
        for ts in ticker_sentiments:
            if ts.get("ticker", "").upper() == ticker.upper():
                score = _safe_float(ts.get("ticker_sentiment_score"))
                sentiment_score = score
                relevance_score = _safe_float(ts.get("relevance_score"))
                label = ts.get("ticker_sentiment_label", "")
                if label:
                    # Map Alpha Vantage sentiment labels to simple positive/negative/neutral
                    label_lower = label.lower()
                    if "bullish" in label_lower:
                        sentiment_label = "positive"
                    elif "bearish" in label_lower:
                        sentiment_label = "negative"
                    else:
                        sentiment_label = "neutral"
                break

        # Fall back to overall sentiment if no ticker-specific one
        if sentiment_label is None:
            overall_score = _safe_float(article.get("overall_sentiment_score"))
            overall_label = article.get("overall_sentiment_label", "")
            sentiment_score = overall_score
            if overall_label:
                label_lower = overall_label.lower()
                if "bullish" in label_lower:
                    sentiment_label = "positive"
                elif "bearish" in label_lower:
                    sentiment_label = "negative"
                else:
                    sentiment_label = "neutral"

        authors = article.get("authors", [])
        author = authors[0] if authors else ""

        news = CompanyNews(
            ticker=ticker,
            title=article.get("title", ""),
            author=author,
            source=article.get("source", ""),
            date=date_str,
            url=article.get("url", ""),
            sentiment=sentiment_label,
            sentiment_score=sentiment_score,
            relevance_score=relevance_score,
        )
        news_list.append(news)

    # Sort by date descending and limit
    news_list.sort(key=lambda x: x.date, reverse=True)
    news_list = news_list[:limit]

    if not news_list:
        return []

    _cache.set_company_news(cache_key, [news.model_dump() for news in news_list])
    return news_list


def get_market_cap(
    ticker: str,
    end_date: str,
    api_key: str = None,
) -> float | None:
    """Fetch market cap from Alpha Vantage."""
    overview = _fetch_company_overview(ticker, api_key=api_key)
    if overview:
        mc = _safe_float(overview.get("MarketCapitalization"))
        if mc:
            return mc

    # Fall back to financial metrics
    financial_metrics = get_financial_metrics(ticker, end_date, api_key=api_key, limit=1)
    if financial_metrics and financial_metrics[0].market_cap:
        return financial_metrics[0].market_cap

    return None


def prices_to_df(prices: list[Price]) -> pd.DataFrame:
    """Convert prices to a DataFrame."""
    df = pd.DataFrame([p.model_dump() for p in prices])
    df["Date"] = pd.to_datetime(df["time"])
    df.set_index("Date", inplace=True)
    numeric_cols = ["open", "close", "high", "low", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.sort_index(inplace=True)
    return df


def get_price_data(ticker: str, start_date: str, end_date: str, api_key: str = None) -> pd.DataFrame:
    """Fetch price data and return as DataFrame."""
    prices = get_prices(ticker, start_date, end_date, api_key=api_key)
    return prices_to_df(prices)


# ===========================================================================
# New Alpha Vantage tools (additional capabilities)
# ===========================================================================


def get_technical_indicator(
    ticker: str,
    indicator: str,
    interval: str = "daily",
    time_period: int = 14,
    series_type: str = "close",
    api_key: str = None,
    **extra_params,
) -> list[TechnicalIndicatorPoint]:
    """
    Fetch a technical indicator from Alpha Vantage.

    Supports: RSI, MACD, BBANDS, SMA, EMA, STOCH, ADX, ATR, OBV, CCI, WILLR,
    AROON, MFI, VWAP, and 50+ others.

    Args:
        ticker: Stock symbol
        indicator: Indicator function name (e.g., 'RSI', 'MACD', 'BBANDS')
        interval: Time interval ('1min', '5min', '15min', '30min', '60min', 'daily', 'weekly', 'monthly')
        time_period: Number of data points used to calculate the indicator
        series_type: Price type ('close', 'open', 'high', 'low')
        api_key: Optional API key
        **extra_params: Additional indicator-specific parameters
    """
    cache_key = f"{ticker}_{indicator}_{interval}_{time_period}_{series_type}"
    if cached := _cache.get_technical_indicators(cache_key):
        return [TechnicalIndicatorPoint(**p) for p in cached]

    params = {
        "symbol": ticker,
        "interval": interval,
        "series_type": series_type,
    }

    # Only add time_period for indicators that use it (not MACD, OBV, etc.)
    indicators_without_time_period = {"MACD", "OBV", "AD", "ADOSC", "BOP", "TRANGE", "HT_TRENDLINE",
                                       "HT_SINE", "HT_TRENDMODE", "HT_DCPERIOD", "HT_DCPHASE", "HT_PHASOR"}
    if indicator.upper() not in indicators_without_time_period:
        params["time_period"] = time_period

    params.update(extra_params)

    data = _av_request(indicator.upper(), api_key=api_key, **params)
    if not data:
        return []

    # Find the technical analysis key in the response
    ta_key = None
    for key in data:
        if key.startswith("Technical Analysis"):
            ta_key = key
            break

    if not ta_key:
        return []

    ta_data = data[ta_key]
    points = []
    for date_str, values in sorted(ta_data.items()):
        parsed_values = {}
        for k, v in values.items():
            fv = _safe_float(v)
            if fv is not None:
                parsed_values[k] = fv
        if parsed_values:
            points.append(TechnicalIndicatorPoint(date=date_str, values=parsed_values))

    if not points:
        return []

    _cache.set_technical_indicators(cache_key, [p.model_dump() for p in points])
    return points


def get_earnings(
    ticker: str,
    api_key: str = None,
    quarterly: bool = True,
) -> list[EarningsData]:
    """
    Fetch earnings data from Alpha Vantage.

    Returns historical earnings with reported EPS, estimated EPS, and surprise data.
    """
    cache_key = f"{ticker}_{'quarterly' if quarterly else 'annual'}"
    if cached := _cache.get_earnings(cache_key):
        return [EarningsData(**e) for e in cached]

    data = _av_request("EARNINGS", api_key=api_key, symbol=ticker)
    if not data:
        return []

    reports = data.get("quarterlyEarnings" if quarterly else "annualEarnings", [])
    if not reports:
        return []

    earnings = []
    for r in reports:
        ed = EarningsData(
            ticker=ticker,
            fiscal_date_ending=r.get("fiscalDateEnding", ""),
            reported_eps=_safe_float(r.get("reportedEPS")),
            estimated_eps=_safe_float(r.get("estimatedEPS")),
            surprise=_safe_float(r.get("surprise")),
            surprise_percentage=_safe_float(r.get("surprisePercentage")),
            reported_date=r.get("reportedDate"),
        )
        earnings.append(ed)

    if not earnings:
        return []

    _cache.set_earnings(cache_key, [e.model_dump() for e in earnings])
    return earnings


def get_economic_indicator(
    indicator: str,
    interval: str = "monthly",
    api_key: str = None,
    **extra_params,
) -> EconomicIndicator | None:
    """
    Fetch economic indicator data from Alpha Vantage.

    Supported indicators:
    - REAL_GDP, REAL_GDP_PER_CAPITA
    - CPI, INFLATION, INFLATION_EXPECTATION
    - UNEMPLOYMENT, NONFARM_PAYROLL
    - FEDERAL_FUNDS_RATE, TREASURY_YIELD
    - CONSUMER_SENTIMENT, RETAIL_SALES, DURABLES

    Args:
        indicator: Indicator function name (e.g., 'CPI', 'FEDERAL_FUNDS_RATE')
        interval: Time interval (varies by indicator: 'annual', 'quarterly', 'monthly', 'daily')
        api_key: Optional API key
        **extra_params: Additional parameters (e.g., maturity='10year' for TREASURY_YIELD)
    """
    cache_key = f"{indicator}_{interval}"
    if cached := _cache.get_economic_indicator(cache_key):
        return EconomicIndicator(**cached)

    params = {}
    # Only add interval for indicators that accept it
    no_interval_indicators = {"REAL_GDP_PER_CAPITA", "UNEMPLOYMENT", "NONFARM_PAYROLL",
                               "INFLATION", "INFLATION_EXPECTATION", "CONSUMER_SENTIMENT",
                               "RETAIL_SALES", "DURABLES"}
    if indicator.upper() not in no_interval_indicators:
        params["interval"] = interval

    params.update(extra_params)

    data = _av_request(indicator.upper(), api_key=api_key, **params)
    if not data or "data" not in data:
        return None

    points = []
    for d in data["data"]:
        value = _safe_float(d.get("value"))
        points.append(EconomicIndicatorPoint(date=d.get("date", ""), value=value))

    result = EconomicIndicator(
        name=data.get("name", indicator),
        interval=data.get("interval", interval),
        unit=data.get("unit", ""),
        data=points,
    )

    _cache.set_economic_indicator(cache_key, result.model_dump())
    return result


def get_company_overview(ticker: str, api_key: str = None) -> dict | None:
    """
    Get full company overview from Alpha Vantage.

    Returns raw dict with all fields: Symbol, AssetType, Name, Description, Sector,
    Industry, MarketCapitalization, EBITDA, PERatio, PEGRatio, BookValue,
    DividendPerShare, DividendYield, EPS, Beta, 52WeekHigh, 52WeekLow,
    50DayMovingAverage, 200DayMovingAverage, AnalystTargetPrice, etc.
    """
    return _fetch_company_overview(ticker, api_key=api_key)
