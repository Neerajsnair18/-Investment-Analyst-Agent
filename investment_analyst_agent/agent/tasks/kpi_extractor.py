"""
Task 2 – KPI Extractor
======================
Extracts structured Key Performance Indicators from the raw financial data
collected in Task 1. Uses a combination of direct field mapping (from yfinance
`info`) and IBM Granite to parse any unstructured text fragments.

Output: `KPIData` dataclass forwarded to the Ratio Calculator.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from agent.llm.ibm_granite import get_granite_client
from agent.tasks.data_gatherer import RawFinancialData

logger = logging.getLogger(__name__)

_NUMERIC_FIELDS: list[tuple[str, str]] = [
    # (yf_info key, KPI label)
    ("marketCap", "market_cap"),
    ("totalRevenue", "total_revenue"),
    ("grossProfits", "gross_profit"),
    ("ebitda", "ebitda"),
    ("netIncomeToCommon", "net_income"),
    ("totalCash", "total_cash"),
    ("totalDebt", "total_debt"),
    ("freeCashflow", "free_cashflow"),
    ("operatingCashflow", "operating_cashflow"),
    ("revenueGrowth", "revenue_growth_yoy"),
    ("earningsGrowth", "earnings_growth_yoy"),
    ("returnOnEquity", "roe"),
    ("returnOnAssets", "roa"),
    ("trailingEps", "eps_trailing"),
    ("forwardEps", "eps_forward"),
    ("bookValue", "book_value_per_share"),
    ("priceToBook", "price_to_book"),
    ("trailingPE", "pe_trailing"),
    ("forwardPE", "pe_forward"),
    ("pegRatio", "peg_ratio"),
    ("dividendYield", "dividend_yield"),
    ("payoutRatio", "payout_ratio"),
    ("beta", "beta"),
    ("52WeekHigh", "high_52w"),
    ("52WeekLow", "low_52w"),
    ("currentPrice", "current_price"),
    ("targetMeanPrice", "analyst_target_price"),
    ("numberOfAnalystOpinions", "analyst_count"),
    ("recommendationMean", "recommendation_score"),
]


@dataclass
class KPIData:
    ticker: str
    company_name: str = ""
    sector: str = ""
    industry: str = ""
    description: str = ""
    kpis: dict[str, float | None] = field(default_factory=dict)
    llm_extracted_insights: str = ""
    errors: list[str] = field(default_factory=list)


class KPIExtractor:
    """
    Pipeline Task 2: Extract KPIs from raw financial data.
    """

    SYSTEM_PROMPT = (
        "You are a financial analyst assistant. "
        "Extract key financial KPIs from the provided company description and AV overview. "
        "Return a JSON object with numeric values for any KPIs you can identify "
        "(e.g. revenue, net_income, profit_margin, debt_to_equity). "
        "Only return valid JSON, nothing else."
    )

    def run(self, raw: RawFinancialData) -> KPIData:
        """
        Extract KPIs from *raw* data.

        Parameters
        ----------
        raw : RawFinancialData
            Output from DataGatherer.

        Returns
        -------
        KPIData
            Structured KPI dataclass.
        """
        logger.info("[KPIExtractor] Extracting KPIs for %s", raw.ticker)
        kpi = KPIData(ticker=raw.ticker)

        info = raw.yf_info
        kpi.company_name = info.get("longName", raw.ticker)
        kpi.sector = info.get("sector", "Unknown")
        kpi.industry = info.get("industry", "Unknown")
        kpi.description = info.get("longBusinessSummary", "")

        # --- Direct numeric mapping ----------------------------------------
        for yf_key, label in _NUMERIC_FIELDS:
            val = info.get(yf_key)
            kpi.kpis[label] = float(val) if val is not None else None

        # --- LLM extraction of any additional context ----------------------
        kpi.llm_extracted_insights = self._llm_extract(raw)

        # Try to augment kpis with LLM output
        try:
            llm_json: dict[str, Any] = json.loads(kpi.llm_extracted_insights)
            for k, v in llm_json.items():
                if k not in kpi.kpis and isinstance(v, (int, float)):
                    kpi.kpis[k] = float(v)
        except (json.JSONDecodeError, TypeError):
            pass  # LLM may return narrative; that's fine

        logger.info("[KPIExtractor] Extracted %d KPIs", len(kpi.kpis))
        return kpi

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _llm_extract(self, raw: RawFinancialData) -> str:
        """Use Granite to extract KPIs from AV overview text."""
        av_text = json.dumps(raw.av_overview, indent=2)[:3000]  # truncate for token budget
        desc = raw.yf_info.get("longBusinessSummary", "")[:1000]

        user_msg = (
            f"Company: {raw.ticker}\n\n"
            f"Business Summary:\n{desc}\n\n"
            f"Alpha Vantage Overview:\n{av_text}\n\n"
            "Extract any additional KPIs not already listed above. Return as JSON."
        )

        try:
            client = get_granite_client()
            return client.chat(self.SYSTEM_PROMPT, user_msg)
        except Exception as exc:  # pragma: no cover
            msg = f"LLM KPI extraction failed: {exc}"
            logger.warning(msg)
            return "{}"
