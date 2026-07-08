"""
Task 3 – Financial Ratio Calculator
=====================================
Calculates standard financial ratios from KPI values produced in Task 2.

Categories:
  - Profitability   (gross margin, net margin, ROE, ROA, EBITDA margin)
  - Liquidity       (current ratio, quick ratio)
  - Leverage        (debt-to-equity, debt-to-assets, interest coverage)
  - Valuation       (P/E, P/B, PEG, EV/EBITDA, dividend yield)
  - Growth          (revenue YoY, earnings YoY)
  - Efficiency      (asset turnover – proxy)

Returns a `FinancialRatios` dataclass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agent.tasks.kpi_extractor import KPIData

logger = logging.getLogger(__name__)


def _safe_div(numerator: Any, denominator: Any) -> float | None:
    """Return numerator/denominator or None if division is impossible."""
    try:
        if numerator is None or denominator is None or denominator == 0:
            return None
        return float(numerator) / float(denominator)
    except (TypeError, ZeroDivisionError, ValueError):
        return None


@dataclass
class FinancialRatios:
    ticker: str
    company_name: str = ""
    # Profitability
    gross_margin: float | None = None
    net_profit_margin: float | None = None
    ebitda_margin: float | None = None
    roe: float | None = None
    roa: float | None = None
    # Valuation
    pe_trailing: float | None = None
    pe_forward: float | None = None
    peg_ratio: float | None = None
    price_to_book: float | None = None
    # Leverage
    debt_to_equity: float | None = None
    # Growth
    revenue_growth_yoy: float | None = None
    earnings_growth_yoy: float | None = None
    # Income / yield
    dividend_yield: float | None = None
    eps_trailing: float | None = None
    eps_forward: float | None = None
    # Price context
    current_price: float | None = None
    analyst_target_price: float | None = None
    upside_potential: float | None = None   # (target - current) / current
    recommendation_score: float | None = None
    beta: float | None = None
    # Raw KPIs are forwarded for downstream tasks
    raw_kpis: dict[str, float | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class RatioCalculator:
    """
    Pipeline Task 3: Calculate financial ratios from extracted KPIs.
    """

    def run(self, kpi: KPIData) -> FinancialRatios:
        """
        Calculate ratios from *kpi*.

        Parameters
        ----------
        kpi : KPIData
            Output from KPIExtractor.

        Returns
        -------
        FinancialRatios
            Calculated ratio dataclass.
        """
        logger.info("[RatioCalculator] Calculating ratios for %s", kpi.ticker)
        k = kpi.kpis
        ratios = FinancialRatios(
            ticker=kpi.ticker,
            company_name=kpi.company_name,
            raw_kpis=k,
        )

        # ---- Profitability -----------------------------------------------
        ratios.gross_margin = _safe_div(k.get("gross_profit"), k.get("total_revenue"))
        ratios.net_profit_margin = _safe_div(k.get("net_income"), k.get("total_revenue"))
        ratios.ebitda_margin = _safe_div(k.get("ebitda"), k.get("total_revenue"))
        ratios.roe = k.get("roe")          # already as decimal from yfinance
        ratios.roa = k.get("roa")

        # ---- Valuation ---------------------------------------------------
        ratios.pe_trailing = k.get("pe_trailing")
        ratios.pe_forward = k.get("pe_forward")
        ratios.peg_ratio = k.get("peg_ratio")
        ratios.price_to_book = k.get("price_to_book")

        # ---- Leverage ----------------------------------------------------
        ratios.debt_to_equity = _safe_div(k.get("total_debt"), k.get("market_cap"))

        # ---- Growth ------------------------------------------------------
        ratios.revenue_growth_yoy = k.get("revenue_growth_yoy")
        ratios.earnings_growth_yoy = k.get("earnings_growth_yoy")

        # ---- Income / Yield ---------------------------------------------
        ratios.dividend_yield = k.get("dividend_yield")
        ratios.eps_trailing = k.get("eps_trailing")
        ratios.eps_forward = k.get("eps_forward")

        # ---- Price Context -----------------------------------------------
        ratios.current_price = k.get("current_price")
        ratios.analyst_target_price = k.get("analyst_target_price")
        ratios.upside_potential = _safe_div(
            (k.get("analyst_target_price") or 0) - (k.get("current_price") or 0),
            k.get("current_price"),
        )
        ratios.recommendation_score = k.get("recommendation_score")
        ratios.beta = k.get("beta")

        logger.info(
            "[RatioCalculator] Done – gross_margin=%.2f%%, net_margin=%.2f%%",
            (ratios.gross_margin or 0) * 100,
            (ratios.net_profit_margin or 0) * 100,
        )
        return ratios
