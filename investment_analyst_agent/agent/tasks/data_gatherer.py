"""
Task 1 – Data Gatherer
======================
Collects raw financial data for a given ticker from:
  - Yahoo Finance  (via yfinance)
  - Alpha Vantage  (REST API – overview + earnings)
  - NewsAPI        (recent headlines for sentiment feed)

Returns a unified `RawFinancialData` dict passed to subsequent pipeline tasks.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

ALPHA_VANTAGE_BASE = "https://www.alphavantage.co/query"
NEWS_API_BASE = "https://newsapi.org/v2/everything"


@dataclass
class RawFinancialData:
    ticker: str
    yf_info: dict[str, Any] = field(default_factory=dict)
    yf_financials: dict[str, Any] = field(default_factory=dict)
    yf_balance_sheet: dict[str, Any] = field(default_factory=dict)
    yf_cashflow: dict[str, Any] = field(default_factory=dict)
    yf_history: list[dict[str, Any]] = field(default_factory=list)
    av_overview: dict[str, Any] = field(default_factory=dict)
    av_earnings: dict[str, Any] = field(default_factory=dict)
    news_headlines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class DataGatherer:
    """
    Pipeline Task 1: Gather raw financial data from multiple sources.
    """

    def __init__(
        self,
        alpha_vantage_key: str | None = None,
        news_api_key: str | None = None,
    ) -> None:
        self.av_key = alpha_vantage_key or os.getenv("ALPHA_VANTAGE_API_KEY", "")
        self.news_key = news_api_key or os.getenv("NEWS_API_KEY", "")

    # ------------------------------------------------------------------ #
    #  Public entry point                                                  #
    # ------------------------------------------------------------------ #

    def run(self, ticker: str) -> RawFinancialData:
        """
        Collect all raw data for *ticker*.

        Parameters
        ----------
        ticker : str
            Stock ticker symbol, e.g. "AAPL".

        Returns
        -------
        RawFinancialData
            Populated dataclass with data from all sources.
        """
        logger.info("[DataGatherer] Collecting data for %s", ticker)
        data = RawFinancialData(ticker=ticker)

        self._collect_yfinance(ticker, data)
        self._collect_alpha_vantage(ticker, data)
        self._collect_news(ticker, data)

        logger.info(
            "[DataGatherer] Done. Headlines=%d, AV_fields=%d",
            len(data.news_headlines),
            len(data.av_overview),
        )
        return data

    # ------------------------------------------------------------------ #
    #  Yahoo Finance                                                       #
    # ------------------------------------------------------------------ #

    def _collect_yfinance(self, ticker: str, data: RawFinancialData) -> None:
        try:
            stock = yf.Ticker(ticker)

            data.yf_info = stock.info or {}

            # Financials – convert DataFrame to dict[column_name -> {index: value}]
            fin = stock.financials
            if fin is not None and not fin.empty:
                data.yf_financials = fin.to_dict()

            bs = stock.balance_sheet
            if bs is not None and not bs.empty:
                data.yf_balance_sheet = bs.to_dict()

            cf = stock.cashflow
            if cf is not None and not cf.empty:
                data.yf_cashflow = cf.to_dict()

            hist = stock.history(period="1y")
            if hist is not None and not hist.empty:
                data.yf_history = hist.reset_index().to_dict(orient="records")

        except Exception as exc:  # pragma: no cover
            msg = f"yfinance error for {ticker}: {exc}"
            logger.warning(msg)
            data.errors.append(msg)

    # ------------------------------------------------------------------ #
    #  Alpha Vantage                                                       #
    # ------------------------------------------------------------------ #

    def _collect_alpha_vantage(self, ticker: str, data: RawFinancialData) -> None:
        if not self.av_key:
            logger.warning("[DataGatherer] ALPHA_VANTAGE_API_KEY not set – skipping AV fetch.")
            return

        for function, attr in [
            ("OVERVIEW", "av_overview"),
            ("EARNINGS", "av_earnings"),
        ]:
            try:
                resp = requests.get(
                    ALPHA_VANTAGE_BASE,
                    params={"function": function, "symbol": ticker, "apikey": self.av_key},
                    timeout=15,
                )
                resp.raise_for_status()
                setattr(data, attr, resp.json())
            except Exception as exc:  # pragma: no cover
                msg = f"Alpha Vantage {function} error: {exc}"
                logger.warning(msg)
                data.errors.append(msg)

    # ------------------------------------------------------------------ #
    #  NewsAPI                                                             #
    # ------------------------------------------------------------------ #

    def _collect_news(self, ticker: str, data: RawFinancialData) -> None:
        if not self.news_key:
            logger.warning("[DataGatherer] NEWS_API_KEY not set – skipping news fetch.")
            return

        try:
            resp = requests.get(
                NEWS_API_BASE,
                params={
                    "q": ticker,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 20,
                    "apiKey": self.news_key,
                },
                timeout=15,
            )
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
            data.news_headlines = [
                a.get("title", "") + " " + (a.get("description") or "")
                for a in articles
            ]
        except Exception as exc:  # pragma: no cover
            msg = f"NewsAPI error: {exc}"
            logger.warning(msg)
            data.errors.append(msg)
