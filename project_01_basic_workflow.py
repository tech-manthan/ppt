# ============================================================
# PROJECT 1: Basic Workflow — Text Summarizer
# Concept: Events & Steps, StartEvent, StopEvent, @step decorator
# ============================================================
# pip install llama-index llama-index-llms-openai
# Set OPENAI_API_KEY in your environment

import re
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
)
from llama_index.llms.openai import OpenAI


# ── Custom Events ────────────────────────────────────────────

class TextCleanedEvent(Event):
    """Carries cleaned text to the summarize step."""
    cleaned_text: str


class SummaryReadyEvent(Event):
    """Carries raw summary to the format step."""
    summary: str


# ── Workflow ─────────────────────────────────────────────────

class TextSummarizerWorkflow(Workflow):
    """
    Flow:
      StartEvent (raw text)
        → [clean_text]  → TextCleanedEvent
        → [summarize]   → SummaryReadyEvent
        → [format_output] → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Clean the raw text
    @step
    async def clean_text(self, ev: StartEvent) -> TextCleanedEvent:
        raw: str = ev.get("raw_text", "")
        print(f"[Step 1] Cleaning text  ({len(raw)} chars)...")

        # Remove extra whitespace, newlines, special chars
        cleaned = re.sub(r"\s+", " ", raw).strip()
        cleaned = re.sub(r"[^\x20-\x7E]", "", cleaned)   # ASCII only

        print(f"[Step 1] Done → {len(cleaned)} chars after cleaning")
        return TextCleanedEvent(cleaned_text=cleaned)

    # Step 2 — Summarise with an LLM
    @step
    async def summarize(self, ev: TextCleanedEvent) -> SummaryReadyEvent:
        print("[Step 2] Summarising text with LLM...")
        response = await self.llm.acomplete(
            f"Summarize the following text in 3-5 sentences:\n\n{ev.cleaned_text}"
        )
        print("[Step 2] Summary received.")
        return SummaryReadyEvent(summary=str(response))

    # Step 3 — Format the final output
    @step
    async def format_output(self, ev: SummaryReadyEvent) -> StopEvent:
        print("[Step 3] Formatting output...")
        formatted = (
            "=" * 50 + "\n"
            "          SUMMARY\n"
            + "=" * 50 + "\n"
            + ev.summary + "\n"
            + "=" * 50
        )
        return StopEvent(result=formatted)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    raw_text = """
    Artificial intelligence (AI) is transforming every industry.
    From healthcare to finance, AI-powered systems are automating
    complex tasks, improving accuracy, and enabling faster decisions.
    Machine learning models are trained on massive datasets to identify
    patterns humans cannot easily detect. Natural language processing
    allows computers to understand and generate human language, while
    computer vision enables machines to interpret images and video.
    The rapid growth of AI raises important ethical questions around
    bias, transparency, and job displacement that society must address.
    """

    workflow = TextSummarizerWorkflow(timeout=60, verbose=True)
    result = await workflow.run(raw_text=raw_text)
    print("\nFINAL OUTPUT:")
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
