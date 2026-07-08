"""
Task 7 – Report Generator
==========================
Aggregates all prior pipeline outputs and uses IBM Granite to produce a
structured investment report with:
  - Executive summary
  - Financial highlights
  - Competitor position
  - Market sentiment assessment
  - Risk analysis
  - Forward-looking recommendation

Returns an `InvestmentReport` dataclass that drives the dashboard.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime

from agent.llm.ibm_granite import get_granite_client
from agent.tasks.competitor_benchmark import BenchmarkResult
from agent.tasks.kpi_extractor import KPIData
from agent.tasks.ratio_calculator import FinancialRatios
from agent.tasks.risk_detector import RiskReport
from agent.tasks.sentiment_analyzer import SentimentResult

logger = logging.getLogger(__name__)


@dataclass
class InvestmentReport:
    # Metadata
    ticker: str
    company_name: str
    sector: str
    industry: str
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

    # Structured sections
    executive_summary: str = ""
    financial_highlights: list[str] = field(default_factory=list)
    competitor_position: str = ""
    sentiment_assessment: str = ""
    risk_analysis: str = ""
    recommendation: str = ""             # BUY / HOLD / SELL / UNDERWEIGHT / OVERWEIGHT
    recommendation_rationale: str = ""
    price_target: float | None = None
    upside_potential_pct: float | None = None

    # Numeric data for dashboard charts
    ratios: FinancialRatios | None = None
    benchmark: BenchmarkResult | None = None
    sentiment: SentimentResult | None = None
    risk: RiskReport | None = None
    kpi: KPIData | None = None

    errors: list[str] = field(default_factory=list)


class ReportGenerator:
    """
    Pipeline Task 7: Generate the final structured investment report using IBM Granite.
    """

    SYSTEM_PROMPT = (
        "You are a top-tier investment analyst at a leading asset management firm. "
        "Generate a structured investment report in JSON format with the following keys:\n"
        "  - executive_summary: 3-4 sentence overview of the company and investment case\n"
        "  - financial_highlights: list of 5-7 bullet points (strings) on key financials\n"
        "  - competitor_position: 2-3 sentences on where the company stands vs peers\n"
        "  - sentiment_assessment: 2 sentences on market sentiment\n"
        "  - risk_analysis: 3-4 sentences summarising key risks\n"
        "  - recommendation: one of BUY, HOLD, SELL, OVERWEIGHT, UNDERWEIGHT\n"
        "  - recommendation_rationale: 3-5 sentences explaining the recommendation\n"
        "Return ONLY valid JSON. Be specific and data-driven."
    )

    def run(
        self,
        kpi: KPIData,
        ratios: FinancialRatios,
        benchmark: BenchmarkResult,
        sentiment: SentimentResult,
        risk: RiskReport,
    ) -> InvestmentReport:
        """
        Generate the final investment report.

        Parameters
        ----------
        kpi       : KPIData             – extracted KPIs (Task 2)
        ratios    : FinancialRatios     – calculated ratios (Task 3)
        benchmark : BenchmarkResult     – competitor comparison (Task 4)
        sentiment : SentimentResult     – market sentiment (Task 5)
        risk      : RiskReport          – risk assessment (Task 6)

        Returns
        -------
        InvestmentReport
        """
        logger.info("[ReportGenerator] Generating report for %s", kpi.ticker)

        report = InvestmentReport(
            ticker=kpi.ticker,
            company_name=kpi.company_name,
            sector=kpi.sector,
            industry=kpi.industry,
            ratios=ratios,
            benchmark=benchmark,
            sentiment=sentiment,
            risk=risk,
            kpi=kpi,
        )

        report.price_target = ratios.analyst_target_price
        report.upside_potential_pct = (
            ratios.upside_potential * 100 if ratios.upside_potential is not None else None
        )

        llm_output = self._call_llm(kpi, ratios, benchmark, sentiment, risk)
        self._parse_llm_output(llm_output, report)

        logger.info(
            "[ReportGenerator] Report ready – recommendation=%s", report.recommendation
        )
        return report

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_context(
        self,
        kpi: KPIData,
        ratios: FinancialRatios,
        benchmark: BenchmarkResult,
        sentiment: SentimentResult,
        risk: RiskReport,
    ) -> str:
        """Build a compact context string for the LLM prompt."""
        ratio_dict = {
            "gross_margin_pct": f"{(ratios.gross_margin or 0)*100:.2f}",
            "net_margin_pct": f"{(ratios.net_profit_margin or 0)*100:.2f}",
            "ebitda_margin_pct": f"{(ratios.ebitda_margin or 0)*100:.2f}",
            "roe_pct": f"{(ratios.roe or 0)*100:.2f}",
            "pe_trailing": ratios.pe_trailing,
            "pe_forward": ratios.pe_forward,
            "debt_to_equity": ratios.debt_to_equity,
            "revenue_growth_yoy_pct": f"{(ratios.revenue_growth_yoy or 0)*100:.2f}",
            "earnings_growth_yoy_pct": f"{(ratios.earnings_growth_yoy or 0)*100:.2f}",
            "beta": ratios.beta,
            "current_price": ratios.current_price,
            "analyst_target": ratios.analyst_target_price,
            "upside_pct": f"{(ratios.upside_potential or 0)*100:.1f}",
        }

        risk_flags = [
            f"[{f.severity}] {f.category}: {f.description}" for f in risk.flags
        ]

        ctx = {
            "company": kpi.company_name,
            "ticker": kpi.ticker,
            "sector": kpi.sector,
            "industry": kpi.industry,
            "description": kpi.description[:800],
            "ratios": ratio_dict,
            "risk_level": risk.overall_risk_level,
            "risk_score": risk.risk_score,
            "risk_flags": risk_flags[:8],
            "sentiment_label": sentiment.label,
            "sentiment_score": sentiment.score,
            "sentiment_themes": sentiment.themes,
            "benchmark_summary": benchmark.llm_benchmark_summary[:600],
        }
        return json.dumps(ctx, indent=2)[:4000]

    def _call_llm(
        self,
        kpi: KPIData,
        ratios: FinancialRatios,
        benchmark: BenchmarkResult,
        sentiment: SentimentResult,
        risk: RiskReport,
    ) -> str:
        context = self._build_context(kpi, ratios, benchmark, sentiment, risk)
        user_msg = (
            f"Investment analysis context:\n\n{context}\n\n"
            "Generate the structured investment report JSON."
        )
        try:
            client = get_granite_client()
            return client.chat(self.SYSTEM_PROMPT, user_msg)
        except Exception as exc:  # pragma: no cover
            logger.warning("LLM report generation failed: %s", exc)
            return "{}"

    def _parse_llm_output(self, llm_output: str, report: InvestmentReport) -> None:
        """Parse structured JSON from LLM into the report dataclass."""
        start = llm_output.find("{")
        if start == -1:
            report.errors.append("LLM returned non-JSON output")
            return

        try:
            data = json.loads(llm_output[start:])
            report.executive_summary = data.get("executive_summary", "")
            report.financial_highlights = data.get("financial_highlights", [])
            report.competitor_position = data.get("competitor_position", "")
            report.sentiment_assessment = data.get("sentiment_assessment", "")
            report.risk_analysis = data.get("risk_analysis", "")
            report.recommendation = data.get("recommendation", "HOLD").upper()
            report.recommendation_rationale = data.get("recommendation_rationale", "")
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse report JSON: %s", exc)
            report.errors.append(f"JSON parse error: {exc}")
