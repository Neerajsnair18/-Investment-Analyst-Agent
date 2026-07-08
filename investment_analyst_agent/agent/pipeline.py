"""
Sequential Task Agent – Pipeline Orchestrator
=============================================
Executes the 7-step investment analysis pipeline in strict sequence:

  Step 1 → DataGatherer         (raw financial data collection)
  Step 2 → KPIExtractor         (structured KPI extraction via Granite)
  Step 3 → RatioCalculator      (financial ratio computation)
  Step 4 → CompetitorBenchmark  (multi-stock benchmarking)
  Step 5 → SentimentAnalyzer    (market sentiment via Granite NLP)
  Step 6 → RiskDetector         (rule-based + LLM risk flags)
  Step 7 → ReportGenerator      (final structured report via Granite)

Each step receives the outputs of all prior steps, enabling progressive
enrichment of the analysis context.

Usage
-----
from agent.pipeline import InvestmentPipeline

pipeline = InvestmentPipeline()
report = pipeline.run(ticker="AAPL", competitors=["MSFT", "GOOGL"])
print(report.recommendation)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.table import Table

from agent.tasks.data_gatherer import DataGatherer, RawFinancialData
from agent.tasks.kpi_extractor import KPIData, KPIExtractor
from agent.tasks.ratio_calculator import FinancialRatios, RatioCalculator
from agent.tasks.competitor_benchmark import BenchmarkResult, CompetitorBenchmark
from agent.tasks.sentiment_analyzer import SentimentResult, SentimentAnalyzer
from agent.tasks.risk_detector import RiskReport, RiskDetector
from agent.tasks.report_generator import InvestmentReport, ReportGenerator

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class PipelineResult:
    """Complete output of the full investment analysis pipeline."""
    ticker: str
    report: InvestmentReport | None = None
    raw_data: RawFinancialData | None = None
    kpi: KPIData | None = None
    ratios: FinancialRatios | None = None
    benchmark: BenchmarkResult | None = None
    sentiment: SentimentResult | None = None
    risk: RiskReport | None = None
    pipeline_errors: list[str] = field(default_factory=list)
    step_timings: dict[str, float] = field(default_factory=dict)
    total_time_seconds: float = 0.0
    success: bool = False


@dataclass
class PipelineStep:
    name: str
    description: str


PIPELINE_STEPS = [
    PipelineStep("Data Gathering",       "Collecting financial data from Yahoo Finance, Alpha Vantage & NewsAPI"),
    PipelineStep("KPI Extraction",       "Extracting Key Performance Indicators using IBM Granite"),
    PipelineStep("Ratio Calculation",    "Computing financial ratios (margins, valuation, leverage, growth)"),
    PipelineStep("Competitor Benchmark", "Benchmarking against peer companies"),
    PipelineStep("Sentiment Analysis",   "Analyzing market news sentiment with IBM Granite NLP"),
    PipelineStep("Risk Detection",       "Identifying investment risks using rules + IBM Granite"),
    PipelineStep("Report Generation",    "Generating structured investment report with IBM Granite"),
]


class InvestmentPipeline:
    """
    Sequential Task Agent: runs each analysis step in order.

    The pipeline is designed to be fault-tolerant – if a non-critical step
    fails, it logs the error and continues so the downstream steps receive
    the best available data.
    """

    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self._gatherer     = DataGatherer()
        self._kpi          = KPIExtractor()
        self._ratios       = RatioCalculator()
        self._benchmark    = CompetitorBenchmark()
        self._sentiment    = SentimentAnalyzer()
        self._risk         = RiskDetector()
        self._report_gen   = ReportGenerator()

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #

    def run(
        self,
        ticker: str,
        competitors: list[str] | None = None,
    ) -> PipelineResult:
        """
        Run the full 7-step investment analysis pipeline.

        Parameters
        ----------
        ticker : str
            Primary stock ticker to analyze (e.g. "AAPL").
        competitors : list[str], optional
            Competitor tickers for benchmarking (e.g. ["MSFT", "GOOGL"]).
            Defaults to an empty list (no competitor analysis).

        Returns
        -------
        PipelineResult
            Full pipeline output including the final InvestmentReport.
        """
        competitors = competitors or []
        result = PipelineResult(ticker=ticker.upper())
        pipeline_start = time.time()

        self._log_header(ticker, competitors)

        # ============================================================
        # Step 1 – Data Gathering
        # ============================================================
        try:
            result.raw_data = self._timed(
                "Data Gathering",
                result,
                lambda: self._gatherer.run(ticker),
            )
        except Exception as exc:
            self._fatal(result, "Data Gathering", exc)
            return result

        # ============================================================
        # Step 2 – KPI Extraction
        # ============================================================
        try:
            result.kpi = self._timed(
                "KPI Extraction",
                result,
                lambda: self._kpi.run(result.raw_data),
            )
        except Exception as exc:
            self._fatal(result, "KPI Extraction", exc)
            return result

        # ============================================================
        # Step 3 – Ratio Calculation
        # ============================================================
        try:
            result.ratios = self._timed(
                "Ratio Calculation",
                result,
                lambda: self._ratios.run(result.kpi),
            )
        except Exception as exc:
            self._fatal(result, "Ratio Calculation", exc)
            return result

        # ============================================================
        # Step 4 – Competitor Benchmarking
        # ============================================================
        try:
            result.benchmark = self._timed(
                "Competitor Benchmark",
                result,
                lambda: self._benchmark.run(result.ratios, competitors),
            )
        except Exception as exc:
            logger.warning("Competitor Benchmark failed (non-fatal): %s", exc)
            result.pipeline_errors.append(f"Competitor Benchmark: {exc}")
            # Provide an empty benchmark so downstream steps don't break
            from agent.tasks.competitor_benchmark import BenchmarkResult
            result.benchmark = BenchmarkResult(
                primary_ticker=ticker,
                primary_ratios=result.ratios,
                llm_benchmark_summary="Benchmark unavailable.",
            )

        # ============================================================
        # Step 5 – Sentiment Analysis
        # ============================================================
        try:
            result.sentiment = self._timed(
                "Sentiment Analysis",
                result,
                lambda: self._sentiment.run(result.raw_data),
            )
        except Exception as exc:
            logger.warning("Sentiment Analysis failed (non-fatal): %s", exc)
            result.pipeline_errors.append(f"Sentiment Analysis: {exc}")
            from agent.tasks.sentiment_analyzer import SentimentResult
            result.sentiment = SentimentResult(ticker=ticker, label="Neutral")

        # ============================================================
        # Step 6 – Risk Detection
        # ============================================================
        try:
            result.risk = self._timed(
                "Risk Detection",
                result,
                lambda: self._risk.run(result.ratios, result.benchmark, result.sentiment),
            )
        except Exception as exc:
            logger.warning("Risk Detection failed (non-fatal): %s", exc)
            result.pipeline_errors.append(f"Risk Detection: {exc}")
            from agent.tasks.risk_detector import RiskReport
            result.risk = RiskReport(ticker=ticker, overall_risk_level="UNKNOWN")

        # ============================================================
        # Step 7 – Report Generation
        # ============================================================
        try:
            result.report = self._timed(
                "Report Generation",
                result,
                lambda: self._report_gen.run(
                    result.kpi,
                    result.ratios,
                    result.benchmark,
                    result.sentiment,
                    result.risk,
                ),
            )
            result.success = True
        except Exception as exc:
            self._fatal(result, "Report Generation", exc)
            return result

        result.total_time_seconds = time.time() - pipeline_start
        self._log_summary(result)
        return result

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _timed(
        self,
        step_name: str,
        result: PipelineResult,
        fn: Any,
    ) -> Any:
        """Execute *fn*, record timing, and log progress."""
        start = time.time()
        step_num = [s.name for s in PIPELINE_STEPS].index(step_name) + 1
        if self.verbose:
            console.print(
                f"  [bold cyan]Step {step_num}/7[/]  {step_name}...",
                end=" ",
            )
        output = fn()
        elapsed = time.time() - start
        result.step_timings[step_name] = round(elapsed, 2)
        if self.verbose:
            console.print(f"[green]✓[/] [dim]{elapsed:.1f}s[/]")
        logger.info("Pipeline step '%s' completed in %.2fs", step_name, elapsed)
        return output

    def _fatal(self, result: PipelineResult, step: str, exc: Exception) -> None:
        msg = f"FATAL in '{step}': {exc}"
        logger.error(msg)
        result.pipeline_errors.append(msg)
        if self.verbose:
            console.print(f"  [red]✗ {msg}[/]")

    def _log_header(self, ticker: str, competitors: list[str]) -> None:
        if not self.verbose:
            return
        console.rule(f"[bold]Investment Analysis Pipeline – {ticker}")
        if competitors:
            console.print(f"  Competitors: {', '.join(competitors)}")
        console.print()

    def _log_summary(self, result: PipelineResult) -> None:
        if not self.verbose or not result.report:
            return

        console.print()
        console.rule("[bold green]Analysis Complete")
        rpt = result.report
        table = Table(show_header=True, header_style="bold")
        table.add_column("Field", style="dim", width=25)
        table.add_column("Value", width=50)
        table.add_row("Ticker", rpt.ticker)
        table.add_row("Company", rpt.company_name)
        table.add_row("Recommendation", f"[bold]{rpt.recommendation}[/]")
        table.add_row(
            "Risk Level",
            f"[red]{rpt.risk.overall_risk_level}[/]" if rpt.risk else "N/A",
        )
        table.add_row(
            "Sentiment",
            rpt.sentiment.label if rpt.sentiment else "N/A",
        )
        table.add_row(
            "Upside Potential",
            f"{rpt.upside_potential_pct:.1f}%" if rpt.upside_potential_pct else "N/A",
        )
        table.add_row(
            "Total Time",
            f"{result.total_time_seconds:.1f}s",
        )
        console.print(table)
        console.print()
        if rpt.executive_summary:
            console.print("[bold]Executive Summary:[/]")
            console.print(rpt.executive_summary)
