# ============================================================
# PROJECT 3: Parallel Execution — Multi-Source Research
# Concept: Fan-out (one event → multiple steps), Fan-in (collect all)
# ============================================================
# pip install llama-index llama-index-llms-openai
# Set OPENAI_API_KEY in your environment

from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
    Context,
)
from llama_index.llms.openai import OpenAI


# ── Custom Events ─────────────────────────────────────────────

class ResearchEvent(Event):
    """Broadcast event — triggers all 3 parallel search steps."""
    topic: str


class WebResultEvent(Event):
    source: str = "Web"
    content: str


class ArxivResultEvent(Event):
    source: str = "ArXiv"
    content: str


class WikiResultEvent(Event):
    source: str = "Wikipedia"
    content: str


# ── Workflow ──────────────────────────────────────────────────

class MultiSourceResearchWorkflow(Workflow):
    """
    Flow:
      StartEvent (topic)
        → [route]         → ResearchEvent (fan-out)
        → [web_search]    → WebResultEvent   ─┐
        → [arxiv_search]  → ArxivResultEvent  ├─ parallel
        → [wiki_search]   → WikiResultEvent  ─┘
        → [merge_results] (fan-in, waits for all 3) → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # ── Fan-out step ──────────────────────────────────────────
    @step
    async def route(self, ctx: Context, ev: StartEvent) -> ResearchEvent:
        topic: str = ev.get("topic", "")
        print(f"[Route] Broadcasting research topic: '{topic}'")
        # Store topic in context for the merge step
        await ctx.set("topic", topic)
        await ctx.set("results_collected", 0)
        return ResearchEvent(topic=topic)

    # ── Parallel Step A — Web Search (simulated) ──────────────
    @step
    async def web_search(self, ev: ResearchEvent) -> WebResultEvent:
        print(f"[Web Search] Searching web for: {ev.topic}")
        response = await self.llm.acomplete(
            f"Simulate a web search result summary for the topic: '{ev.topic}'. "
            "Write 3-4 sentences as if from a top Google result."
        )
        return WebResultEvent(content=str(response))

    # ── Parallel Step B — ArXiv Search (simulated) ────────────
    @step
    async def arxiv_search(self, ev: ResearchEvent) -> ArxivResultEvent:
        print(f"[ArXiv Search] Searching papers for: {ev.topic}")
        response = await self.llm.acomplete(
            f"Simulate an ArXiv paper abstract summary for the topic: '{ev.topic}'. "
            "Write 3-4 sentences in academic style."
        )
        return ArxivResultEvent(content=str(response))

    # ── Parallel Step C — Wikipedia Search (simulated) ────────
    @step
    async def wiki_search(self, ev: ResearchEvent) -> WikiResultEvent:
        print(f"[Wikipedia] Searching Wikipedia for: {ev.topic}")
        response = await self.llm.acomplete(
            f"Simulate a Wikipedia summary for the topic: '{ev.topic}'. "
            "Write 3-4 sentences as a factual encyclopedia entry."
        )
        return WikiResultEvent(content=str(response))

    # ── Fan-in step — waits for ALL 3 results ─────────────────
    @step
    async def merge_results(
        self,
        ctx: Context,
        ev: WebResultEvent | ArxivResultEvent | WikiResultEvent,
    ) -> StopEvent | None:
        """
        This step is called 3 times (once per result type).
        We collect them in context and only proceed when all 3 arrive.
        """
        # Store whichever result just arrived
        await ctx.set(f"result_{ev.source}", ev.content)

        collected = await ctx.get("results_collected", default=0)
        collected += 1
        await ctx.set("results_collected", collected)

        print(f"[Merge] Received result from {ev.source} ({collected}/3)")

        if collected < 3:
            return None  # Wait for more results

        # All 3 arrived — merge and synthesise
        print("[Merge] All sources received. Synthesising final report...")
        topic    = await ctx.get("topic")
        web_res  = await ctx.get("result_Web",       default="N/A")
        arxiv_res= await ctx.get("result_ArXiv",     default="N/A")
        wiki_res = await ctx.get("result_Wikipedia", default="N/A")

        synthesis = await self.llm.acomplete(
            f"Synthesize the following 3 sources about '{topic}' into one "
            "cohesive research summary (5-6 sentences):\n\n"
            f"Web: {web_res}\n\nArXiv: {arxiv_res}\n\nWikipedia: {wiki_res}"
        )

        report = (
            "\n" + "=" * 55 + "\n"
            f"  RESEARCH REPORT: {topic.upper()}\n"
            + "=" * 55 + "\n\n"
            f"🌐 Web:\n{web_res}\n\n"
            f"📄 ArXiv:\n{arxiv_res}\n\n"
            f"📖 Wikipedia:\n{wiki_res}\n\n"
            + "-" * 55 + "\n"
            f"✅ Synthesis:\n{synthesis}\n"
            + "=" * 55
        )
        return StopEvent(result=report)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = MultiSourceResearchWorkflow(timeout=120, verbose=True)
    result = await workflow.run(topic="Quantum Computing")
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
