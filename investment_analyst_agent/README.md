# Sequential Task Agent – Investment Analyst

## Overview

An intelligent investment analyst powered by **IBM Langflow** and **IBM Granite models**.
The agent executes a sequential, multi-step pipeline that automates every stage of the
investment research workflow: data gathering → KPI extraction → financial ratio calculation →
competitor benchmarking → market sentiment analysis → risk detection → structured report
generation.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                  Sequential Task Agent Pipeline                     │
│                                                                     │
│  [1] Data Gathering        →  Yahoo Finance API / Alpha Vantage     │
│  [2] KPI Extraction        →  IBM Granite (LLM Parser)              │
│  [3] Financial Ratios      →  Python Calculation Engine             │
│  [4] Competitor Benchmark  →  Multi-Stock Comparison Module         │
│  [5] Sentiment Analysis    →  IBM Granite (NLP Sentiment)           │
│  [6] Risk Detection        →  Rule-Based + LLM Hybrid               │
│  [7] Report Generation     →  IBM Granite (Structured Output)       │
│  [8] Dashboard             →  HTML Dashboard                        │
└─────────────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Layer              | Technology                          |
|--------------------|-------------------------------------|
| Orchestration      | IBM Langflow (Sequential Pipeline)  |
| LLM                | IBM Granite (via watsonx.ai)        |
| Data Sources       | Yahoo Finance, Alpha Vantage, NewsAPI|
| Backend            | Python 3.11+                        |
| API Layer          | FastAPI                             |
| Dashboard          | HTML + CSS (self-contained)         |
| Config             | JSON (Langflow flow export)         |

---

## Project Structure

```
investment_analyst_agent/
├── README.md
├── requirements.txt
├── .env.example
├── agent/
│   ├── __init__.py
│   ├── pipeline.py          # Sequential orchestration engine
│   ├── tasks/
│   │   ├── __init__.py
│   │   ├── data_gatherer.py
│   │   ├── kpi_extractor.py
│   │   ├── ratio_calculator.py
│   │   ├── competitor_benchmark.py
│   │   ├── sentiment_analyzer.py
│   │   ├── risk_detector.py
│   │   └── report_generator.py
│   └── llm/
│       ├── __init__.py
│       └── ibm_granite.py   # IBM Granite (watsonx.ai) client
├── api/
│   ├── __init__.py
│   └── server.py            # FastAPI server
├── flows/
│   └── investment_analyst_flow.json   # Langflow pipeline export
└── dashboard/
    └── index.html           # Investment analyst dashboard
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# Edit .env with your IBM watsonx.ai and data API keys

# 3. Run the API server
uvicorn api.server:app --reload --port 8000

# 4. Analyze a stock
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "competitors": ["MSFT", "GOOGL"]}'

# 5. Open the dashboard
open dashboard/index.html
```

---

## IBM Langflow Integration

Import `flows/investment_analyst_flow.json` into IBM Langflow to get the
full visual pipeline. Each node in the flow maps to a task module in `agent/tasks/`.

---

## Environment Variables

| Variable                  | Description                           |
|---------------------------|---------------------------------------|
| `IBM_WATSON_URL`          | watsonx.ai endpoint URL               |
| `IBM_API_KEY`             | IBM Cloud API key                     |
| `IBM_PROJECT_ID`          | watsonx.ai project ID                 |
| `IBM_MODEL_ID`            | Granite model ID (default: granite-13b-chat-v2) |
| `ALPHA_VANTAGE_API_KEY`   | Alpha Vantage financial data API key  |
| `NEWS_API_KEY`            | NewsAPI key for market sentiment      |
