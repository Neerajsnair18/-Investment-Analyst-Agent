"""
Task 6 – Risk Detector
========================
Combines rule-based financial risk checks with IBM Granite's contextual
reasoning to produce a prioritized list of risk flags and an overall
risk level for the stock.

Risk categories:
  - Valuation Risk    (extreme P/E, negative PEG)
  - Leverage Risk     (high debt-to-equity)
  - Profitability Risk(negative or declining margins)
  - Growth Risk       (declining revenue / earnings)
  - Sentiment Risk    (bearish market news)
  - Volatility Risk   (high beta)
  - Analyst Risk      (wide gap between price and target)

Returns a `RiskReport` dataclass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agent.llm.ibm_granite import get_granite_client
from agent.tasks.competitor_benchmark import BenchmarkResult
from agent.tasks.ratio_calculator import FinancialRatios
from agent.tasks.sentiment_analyzer import SentimentResult

logger = logging.getLogger(__name__)


@dataclass
class RiskFlag:
    category: str
    severity: str       # HIGH | MEDIUM | LOW
    description: str


@dataclass
class RiskReport:
    ticker: str
    overall_risk_level: str = "MEDIUM"   # LOW | MEDIUM | HIGH | CRITICAL
    risk_score: int = 0                  # 0-100 (higher = riskier)
    flags: list[RiskFlag] = field(default_factory=list)
    llm_risk_narrative: str = ""
    errors: list[str] = field(default_factory=list)


class RiskDetector:
    """
    Pipeline Task 6: Detect and score investment risks using rules + LLM.
    """

    SYSTEM_PROMPT = (
        "You are a risk analyst at a top-tier investment bank. "
        "Given the following risk flags for a stock, write a concise risk assessment "
        "(4-6 sentences). Highlight the most critical risks and their potential impact "
        "on the investment thesis. Be direct and professional."
    )

    def run(
        self,
        ratios: FinancialRatios,
        benchmark: BenchmarkResult,
        sentiment: SentimentResult,
    ) -> RiskReport:
        """
        Detect risks for the primary ticker.

        Parameters
        ----------
        ratios : FinancialRatios
            Calculated ratios from Task 3.
        benchmark : BenchmarkResult
            Competitor comparison from Task 4.
        sentiment : SentimentResult
            Market sentiment from Task 5.

        Returns
        -------
        RiskReport
        """
        logger.info("[RiskDetector] Detecting risks for %s", ratios.ticker)
        report = RiskReport(ticker=ratios.ticker)

        self._check_valuation_risk(ratios, report)
        self._check_leverage_risk(ratios, report)
        self._check_profitability_risk(ratios, report)
        self._check_growth_risk(ratios, report)
        self._check_sentiment_risk(sentiment, report)
        self._check_volatility_risk(ratios, report)
        self._check_analyst_risk(ratios, report)

        # Compute composite risk score
        weight_map = {"HIGH": 20, "MEDIUM": 8, "LOW": 3}
        report.risk_score = min(100, sum(weight_map[f.severity] for f in report.flags))

        if report.risk_score >= 60:
            report.overall_risk_level = "CRITICAL"
        elif report.risk_score >= 40:
            report.overall_risk_level = "HIGH"
        elif report.risk_score >= 20:
            report.overall_risk_level = "MEDIUM"
        else:
            report.overall_risk_level = "LOW"

        # LLM narrative
        report.llm_risk_narrative = self._llm_narrative(report)

        logger.info(
            "[RiskDetector] Risk level=%s, score=%d, flags=%d",
            report.overall_risk_level,
            report.risk_score,
            len(report.flags),
        )
        return report

    # ------------------------------------------------------------------ #
    #  Rule-based checks                                                   #
    # ------------------------------------------------------------------ #

    def _check_valuation_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.pe_trailing is not None:
            if r.pe_trailing < 0:
                rpt.flags.append(RiskFlag("Valuation", "HIGH", "Negative trailing P/E (company currently unprofitable)"))
            elif r.pe_trailing > 50:
                rpt.flags.append(RiskFlag("Valuation", "MEDIUM", f"High trailing P/E of {r.pe_trailing:.1f}x – elevated expectations"))
        if r.peg_ratio is not None and r.peg_ratio > 2.5:
            rpt.flags.append(RiskFlag("Valuation", "MEDIUM", f"High PEG ratio of {r.peg_ratio:.2f} – growth may be overpriced"))
        if r.price_to_book is not None and r.price_to_book > 10:
            rpt.flags.append(RiskFlag("Valuation", "LOW", f"Elevated Price-to-Book ratio of {r.price_to_book:.2f}x"))

    def _check_leverage_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.debt_to_equity is not None:
            if r.debt_to_equity > 0.8:
                rpt.flags.append(RiskFlag("Leverage", "HIGH", f"High debt-to-equity of {r.debt_to_equity:.2f} – significant financial leverage"))
            elif r.debt_to_equity > 0.5:
                rpt.flags.append(RiskFlag("Leverage", "MEDIUM", f"Moderate debt-to-equity of {r.debt_to_equity:.2f}"))

    def _check_profitability_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.net_profit_margin is not None and r.net_profit_margin < 0:
            rpt.flags.append(RiskFlag("Profitability", "HIGH", f"Negative net profit margin ({r.net_profit_margin*100:.1f}%)"))
        if r.gross_margin is not None and r.gross_margin < 0.15:
            rpt.flags.append(RiskFlag("Profitability", "MEDIUM", f"Low gross margin of {r.gross_margin*100:.1f}%"))
        if r.roe is not None and r.roe < 0:
            rpt.flags.append(RiskFlag("Profitability", "MEDIUM", "Negative Return on Equity"))

    def _check_growth_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.revenue_growth_yoy is not None and r.revenue_growth_yoy < -0.05:
            rpt.flags.append(RiskFlag("Growth", "HIGH", f"Revenue declining YoY ({r.revenue_growth_yoy*100:.1f}%)"))
        if r.earnings_growth_yoy is not None and r.earnings_growth_yoy < -0.10:
            rpt.flags.append(RiskFlag("Growth", "MEDIUM", f"Earnings declining YoY ({r.earnings_growth_yoy*100:.1f}%)"))

    def _check_sentiment_risk(self, s: SentimentResult, rpt: RiskReport) -> None:
        if s.score < -0.3:
            rpt.flags.append(RiskFlag("Sentiment", "HIGH", f"Strongly bearish market sentiment (score={s.score:.2f})"))
        elif s.score < 0:
            rpt.flags.append(RiskFlag("Sentiment", "LOW", f"Mildly bearish market sentiment (score={s.score:.2f})"))

    def _check_volatility_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.beta is not None:
            if r.beta > 1.5:
                rpt.flags.append(RiskFlag("Volatility", "HIGH", f"High beta of {r.beta:.2f} – significantly more volatile than the market"))
            elif r.beta > 1.2:
                rpt.flags.append(RiskFlag("Volatility", "MEDIUM", f"Elevated beta of {r.beta:.2f}"))

    def _check_analyst_risk(self, r: FinancialRatios, rpt: RiskReport) -> None:
        if r.upside_potential is not None and r.upside_potential < -0.15:
            rpt.flags.append(RiskFlag("Analyst", "MEDIUM",
                f"Stock trading {abs(r.upside_potential)*100:.1f}% above analyst consensus target"))
        if r.recommendation_score is not None and r.recommendation_score > 3.5:
            rpt.flags.append(RiskFlag("Analyst", "MEDIUM",
                f"Weak analyst consensus (score={r.recommendation_score:.1f}/5; closer to Sell)"))

    # ------------------------------------------------------------------ #
    #  LLM narrative                                                       #
    # ------------------------------------------------------------------ #

    def _llm_narrative(self, report: RiskReport) -> str:
        flags_text = "\n".join(
            f"- [{f.severity}] {f.category}: {f.description}" for f in report.flags
        ) or "No significant risk flags detected."

        user_msg = (
            f"Ticker: {report.ticker}\n"
            f"Overall Risk Level: {report.overall_risk_level}\n"
            f"Risk Score: {report.risk_score}/100\n\n"
            f"Risk Flags:\n{flags_text}\n\n"
            "Write a concise risk assessment for this investment."
        )
        try:
            client = get_granite_client()
            return client.chat(self.SYSTEM_PROMPT, user_msg)
        except Exception as exc:  # pragma: no cover
            logger.warning("LLM risk narrative failed: %s", exc)
            return f"Risk level: {report.overall_risk_level}. Score: {report.risk_score}/100."
