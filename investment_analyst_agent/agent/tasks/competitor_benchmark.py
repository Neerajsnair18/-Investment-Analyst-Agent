"""
Task 4 – Competitor Benchmarking
=================================
Runs the DataGatherer + KPIExtractor + RatioCalculator pipeline for each
competitor ticker, then compares key ratios against the primary company.

Returns a `BenchmarkResult` dataclass containing a comparison table and
an IBM Granite-generated narrative summary.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from agent.llm.ibm_granite import get_granite_client
from agent.tasks.data_gatherer import DataGatherer
from agent.tasks.kpi_extractor import KPIExtractor
from agent.tasks.ratio_calculator import FinancialRatios, RatioCalculator

logger = logging.getLogger(__name__)

_COMPARE_FIELDS: list[str] = [
    "gross_margin",
    "net_profit_margin",
    "ebitda_margin",
    "roe",
    "roa",
    "pe_trailing",
    "pe_forward",
    "price_to_book",
    "debt_to_equity",
    "revenue_growth_yoy",
    "earnings_growth_yoy",
    "beta",
    "dividend_yield",
]


@dataclass
class BenchmarkResult:
    primary_ticker: str
    primary_ratios: FinancialRatios | None = None
    competitor_ratios: dict[str, FinancialRatios] = field(default_factory=dict)
    comparison_table: list[dict] = field(default_factory=list)   # list of row dicts
    llm_benchmark_summary: str = ""
    errors: list[str] = field(default_factory=list)


class CompetitorBenchmark:
    """
    Pipeline Task 4: Compare the primary stock against a list of competitors.
    """

    SYSTEM_PROMPT = (
        "You are a senior equity analyst. "
        "Given a financial ratio comparison table across companies, write a concise "
        "benchmark summary (3-5 sentences). Highlight the primary company's strengths "
        "and weaknesses relative to competitors. Be specific and data-driven."
    )

    def __init__(self) -> None:
        self._gatherer = DataGatherer()
        self._kpi_extractor = KPIExtractor()
        self._ratio_calc = RatioCalculator()

    def run(
        self,
        primary_ratios: FinancialRatios,
        competitor_tickers: list[str],
    ) -> BenchmarkResult:
        """
        Benchmark *primary_ratios* against *competitor_tickers*.

        Parameters
        ----------
        primary_ratios : FinancialRatios
            Ratios already computed for the primary company.
        competitor_tickers : list[str]
            Ticker symbols to benchmark against.

        Returns
        -------
        BenchmarkResult
        """
        logger.info(
            "[CompetitorBenchmark] Benchmarking %s vs %s",
            primary_ratios.ticker,
            competitor_tickers,
        )
        result = BenchmarkResult(
            primary_ticker=primary_ratios.ticker,
            primary_ratios=primary_ratios,
        )

        # Gather & compute ratios for each competitor
        for ticker in competitor_tickers:
            try:
                raw = self._gatherer.run(ticker)
                kpi = self._kpi_extractor.run(raw)
                ratios = self._ratio_calc.run(kpi)
                result.competitor_ratios[ticker] = ratios
            except Exception as exc:  # pragma: no cover
                msg = f"Failed to process competitor {ticker}: {exc}"
                logger.warning(msg)
                result.errors.append(msg)

        # Build comparison table
        result.comparison_table = self._build_table(
            primary_ratios, result.competitor_ratios
        )

        # LLM narrative
        result.llm_benchmark_summary = self._llm_summary(result.comparison_table)

        return result

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_table(
        self,
        primary: FinancialRatios,
        competitors: dict[str, FinancialRatios],
    ) -> list[dict]:
        """Return a list of dicts, one per metric row."""
        rows: list[dict] = []
        all_tickers = [primary.ticker] + list(competitors.keys())
        all_ratios: dict[str, FinancialRatios] = {primary.ticker: primary, **competitors}

        for field_name in _COMPARE_FIELDS:
            row: dict = {"metric": field_name.replace("_", " ").title()}
            for ticker in all_tickers:
                val = getattr(all_ratios[ticker], field_name, None)
                row[ticker] = f"{val:.4f}" if val is not None else "N/A"
            rows.append(row)

        return rows

    def _llm_summary(self, comparison_table: list[dict]) -> str:
        """Ask Granite to narrate the benchmark table."""
        table_json = json.dumps(comparison_table, indent=2)[:3500]
        user_msg = (
            f"Here is a financial ratio comparison table:\n\n{table_json}\n\n"
            "Write a concise benchmark summary for the primary company (first column)."
        )
        try:
            client = get_granite_client()
            return client.chat(self.SYSTEM_PROMPT, user_msg)
        except Exception as exc:  # pragma: no cover
            logger.warning("LLM benchmark summary failed: %s", exc)
            return "Benchmark summary unavailable."
