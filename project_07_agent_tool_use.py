# ============================================================
# PROJECT 7: Agent + Tool Use — Financial Analysis Workflow
# Concept: Agent steps call tools dynamically (ReAct pattern)
# ============================================================
# pip install llama-index llama-index-llms-openai
# Set OPENAI_API_KEY in your environment

import json
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
    Context,
)
from llama_index.core.tools import FunctionTool
from llama_index.core.agent import ReActAgent
from llama_index.llms.openai import OpenAI


# ── Custom Events ─────────────────────────────────────────────

class DataFetchedEvent(Event):
    company: str
    analysis_type: str
    raw_data: dict


class AnalysisReadyEvent(Event):
    company: str
    analysis_type: str
    analysis: str


# ── Tools (simulated financial data) ─────────────────────────

def get_financial_ratios(company: str) -> str:
    """Returns key financial ratios for a company."""
    mock_data = {
        "default": {
            "P/E Ratio": 25.4,
            "P/B Ratio": 3.2,
            "ROE": "18.5%",
            "Debt/Equity": 0.45,
            "Current Ratio": 2.1,
            "Gross Margin": "42%",
        }
    }
    data = mock_data.get(company.lower(), mock_data["default"])
    return json.dumps(data)


def get_recent_news(company: str) -> str:
    """Returns recent news headlines about a company."""
    return json.dumps([
        f"{company} reports record Q3 revenue of $5.2B, up 18% YoY",
        f"{company} announces expansion into Southeast Asian markets",
        f"{company} CEO discusses AI strategy at investor day",
        f"Analysts upgrade {company} to 'Buy' with $220 price target",
    ])


def calculate_growth(revenue_current: float, revenue_previous: float) -> str:
    """Calculates year-over-year revenue growth percentage."""
    growth = ((revenue_current - revenue_previous) / revenue_previous) * 100
    return f"YoY Revenue Growth: {growth:.2f}%"


def get_competitor_comparison(company: str) -> str:
    """Returns comparison with top competitors."""
    return json.dumps({
        "company": company,
        "market_share": "23%",
        "vs_competitor_1": {"name": "CompA", "market_share": "31%", "P/E": 28},
        "vs_competitor_2": {"name": "CompB", "market_share": "19%", "P/E": 22},
        "competitive_position": "Strong #2 player with growing share",
    })


# ── Tools as FunctionTool ─────────────────────────────────────

tools = [
    FunctionTool.from_defaults(fn=get_financial_ratios,    name="get_financial_ratios"),
    FunctionTool.from_defaults(fn=get_recent_news,         name="get_recent_news"),
    FunctionTool.from_defaults(fn=calculate_growth,        name="calculate_growth"),
    FunctionTool.from_defaults(fn=get_competitor_comparison, name="get_competitor_comparison"),
]


# ── Workflow ──────────────────────────────────────────────────

class FinancialAnalysisWorkflow(Workflow):
    """
    Flow:
      StartEvent (company + analysis type)
        → [fetch_data]      → DataFetchedEvent
        → [agent_analyze]   → AnalysisReadyEvent
          (agent calls tools: ratios, news, growth, competitors)
        → [generate_report] → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Fetch raw financial data
    @step
    async def fetch_data(self, ev: StartEvent) -> DataFetchedEvent:
        company: str       = ev.get("company", "TechCorp")
        analysis_type: str = ev.get("analysis_type", "comprehensive")
        print(f"[Step 1] Fetching data for: {company} ({analysis_type} analysis)")

        # Simulate fetching raw data
        raw_data = {
            "company": company,
            "revenue_current": 5200,   # $M
            "revenue_previous": 4400,
            "employees": 42000,
            "sector": "Technology",
        }
        return DataFetchedEvent(
            company=company,
            analysis_type=analysis_type,
            raw_data=raw_data,
        )

    # Step 2 — Agent uses tools to analyze
    @step
    async def agent_analyze(self, ev: DataFetchedEvent) -> AnalysisReadyEvent:
        print(f"[Step 2] Agent analyzing {ev.company} with tools...")

        agent = ReActAgent.from_tools(tools, llm=self.llm, verbose=True)

        task = (
            f"Perform a {ev.analysis_type} financial analysis of {ev.company}. "
            f"Raw data: {json.dumps(ev.raw_data)}\n\n"
            "Use the available tools to:\n"
            "1. Get financial ratios\n"
            "2. Calculate YoY growth (current: 5200, previous: 4400)\n"
            "3. Get recent news\n"
            "4. Compare with competitors\n\n"
            "Summarize all findings in a structured analysis."
        )

        response = agent.chat(task)
        return AnalysisReadyEvent(
            company=ev.company,
            analysis_type=ev.analysis_type,
            analysis=str(response),
        )

    # Step 3 — Generate final investment report
    @step
    async def generate_report(self, ev: AnalysisReadyEvent) -> StopEvent:
        print("[Step 3] Generating final investment report...")

        report_prompt = (
            f"Based on the following analysis of {ev.company}, "
            "write a structured investment report with sections:\n"
            "1. Executive Summary\n"
            "2. Financial Health\n"
            "3. Growth Prospects\n"
            "4. Risks\n"
            "5. Investment Recommendation (Buy/Hold/Sell + reason)\n\n"
            f"Analysis:\n{ev.analysis}"
        )
        report = await self.llm.acomplete(report_prompt)

        final = (
            "\n" + "=" * 60 + "\n"
            f"  📊 FINANCIAL REPORT: {ev.company.upper()}\n"
            + "=" * 60 + "\n"
            + str(report) + "\n"
            + "=" * 60
        )
        return StopEvent(result=final)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = FinancialAnalysisWorkflow(timeout=180, verbose=True)
    result = await workflow.run(
        company="TechCorp",
        analysis_type="comprehensive"
    )
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
