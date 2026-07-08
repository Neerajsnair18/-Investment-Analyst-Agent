"""
Task 5 – Market Sentiment Analyzer
=====================================
Analyzes news headlines collected in Task 1 using IBM Granite to produce:
  - An overall sentiment score  (-1.0 to +1.0)
  - A sentiment label           (Bullish / Neutral / Bearish)
  - A brief narrative summary   of key market themes

Returns a `SentimentResult` dataclass.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from agent.llm.ibm_granite import get_granite_client
from agent.tasks.data_gatherer import RawFinancialData

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    ticker: str
    score: float = 0.0             # -1.0 (very bearish) to +1.0 (very bullish)
    label: str = "Neutral"         # Bullish | Neutral | Bearish
    headline_count: int = 0
    themes: list[str] = field(default_factory=list)
    narrative: str = ""
    errors: list[str] = field(default_factory=list)


class SentimentAnalyzer:
    """
    Pipeline Task 5: Analyze market sentiment from news headlines using IBM Granite.
    """

    SYSTEM_PROMPT = (
        "You are a financial market sentiment analyst. "
        "Analyze the following news headlines about a stock and return a JSON object with:\n"
        "  - score: float between -1.0 (very bearish) and +1.0 (very bullish)\n"
        "  - label: one of 'Bullish', 'Neutral', or 'Bearish'\n"
        "  - themes: list of 3-5 key market themes identified\n"
        "  - narrative: 2-3 sentence summary of market sentiment\n"
        "Return ONLY valid JSON."
    )

    def run(self, raw: RawFinancialData) -> SentimentResult:
        """
        Analyze sentiment from headlines in *raw*.

        Parameters
        ----------
        raw : RawFinancialData
            Output from DataGatherer (news_headlines field used).

        Returns
        -------
        SentimentResult
        """
        logger.info(
            "[SentimentAnalyzer] Analyzing %d headlines for %s",
            len(raw.news_headlines),
            raw.ticker,
        )
        result = SentimentResult(
            ticker=raw.ticker,
            headline_count=len(raw.news_headlines),
        )

        if not raw.news_headlines:
            result.label = "Neutral"
            result.narrative = "No news headlines available for sentiment analysis."
            return result

        llm_output = self._call_llm(raw.ticker, raw.news_headlines)
        self._parse_llm_output(llm_output, result)

        logger.info(
            "[SentimentAnalyzer] Sentiment=%s (score=%.2f)",
            result.label,
            result.score,
        )
        return result

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _call_llm(self, ticker: str, headlines: list[str]) -> str:
        # Pass up to 20 headlines to stay within token budget
        sample = headlines[:20]
        numbered = "\n".join(f"{i+1}. {h}" for i, h in enumerate(sample))
        user_msg = (
            f"Stock ticker: {ticker}\n\n"
            f"Recent news headlines:\n{numbered}\n\n"
            "Analyze the sentiment and return the JSON object as instructed."
        )
        try:
            client = get_granite_client()
            return client.chat(self.SYSTEM_PROMPT, user_msg)
        except Exception as exc:  # pragma: no cover
            logger.warning("LLM sentiment call failed: %s", exc)
            return '{"score": 0, "label": "Neutral", "themes": [], "narrative": "LLM unavailable."}'

    def _parse_llm_output(self, llm_output: str, result: SentimentResult) -> None:
        """Parse JSON from LLM output into *result*, with graceful fallback."""
        # Find the first '{' to handle models that prepend narrative text
        start = llm_output.find("{")
        if start == -1:
            result.narrative = llm_output
            return

        try:
            data = json.loads(llm_output[start:])
            result.score = float(data.get("score", 0.0))
            result.label = data.get("label", "Neutral")
            result.themes = data.get("themes", [])
            result.narrative = data.get("narrative", "")
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse sentiment JSON: %s", exc)
            result.narrative = llm_output
