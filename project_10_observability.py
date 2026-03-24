# ============================================================
# PROJECT 10: Observability & Debugging — Document Processing
# Concept: draw_all_possible_flows, draw_most_recent_execution,
#          verbose logging, step timing, callbacks
# ============================================================
# pip install llama-index llama-index-llms-openai pyvis
# Set OPENAI_API_KEY in your environment

import time
import asyncio
from typing import List
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
    Context,
)
from llama_index.core import Document, VectorStoreIndex
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding


# ── Custom Events ─────────────────────────────────────────────

class ParsedEvent(Event):
    raw_text: str
    char_count: int
    parse_time_ms: float


class ChunkedEvent(Event):
    chunks: List[str]
    chunk_count: int
    chunk_time_ms: float


class EmbeddedEvent(Event):
    chunks: List[str]
    embed_time_ms: float
    doc_ids: List[str]


# ── Step Timer Helper ─────────────────────────────────────────

class StepTimer:
    def __init__(self, step_name: str):
        self.step_name = step_name
        self.start     = 0.0

    def __enter__(self):
        self.start = time.time()
        print(f"\n[⏱  START] {self.step_name}")
        return self

    def elapsed_ms(self) -> float:
        return (time.time() - self.start) * 1000

    def __exit__(self, *args):
        elapsed = self.elapsed_ms()
        print(f"[⏱  END  ] {self.step_name} → {elapsed:.1f}ms")


# ── Workflow ──────────────────────────────────────────────────

class ObservableDocWorkflow(Workflow):
    """
    Fully instrumented document processing pipeline.
    Every step logs: input size, output size, timing, and status.

    Flow:
      StartEvent (document text)
        → [parse]   → logs char count & time  → ParsedEvent
        → [chunk]   → logs chunk count & time → ChunkedEvent
        → [embed]   → logs embed time         → EmbeddedEvent
        → [store]   → logs success/failure    → StopEvent
    """

    llm   = OpenAI(model="gpt-4o-mini")
    embed = OpenAIEmbedding()

    # Step 1 — Parse document
    @step
    async def parse(self, ctx: Context, ev: StartEvent) -> ParsedEvent:
        with StepTimer("PARSE") as t:
            raw_text: str = ev.get("document_text", "")
            await ctx.set("original_length", len(raw_text))

            # Simulate parsing: strip whitespace, normalize
            import re
            parsed = re.sub(r"\s+", " ", raw_text).strip()
            elapsed = t.elapsed_ms()

        print(f"  📄 Input:  {len(raw_text)} chars")
        print(f"  📄 Output: {len(parsed)} chars after cleaning")
        await ctx.set("parse_time_ms", elapsed)
        return ParsedEvent(
            raw_text=parsed,
            char_count=len(parsed),
            parse_time_ms=elapsed,
        )

    # Step 2 — Chunk document into segments
    @step
    async def chunk(self, ctx: Context, ev: ParsedEvent) -> ChunkedEvent:
        with StepTimer("CHUNK") as t:
            # Simple sentence-based chunking (~200 chars per chunk)
            CHUNK_SIZE = 200
            text   = ev.raw_text
            chunks = [
                text[i:i+CHUNK_SIZE]
                for i in range(0, len(text), CHUNK_SIZE)
                if text[i:i+CHUNK_SIZE].strip()
            ]
            elapsed = t.elapsed_ms()

        print(f"  🔪 Chunks created: {len(chunks)}")
        print(f"  🔪 Avg chunk size: {sum(len(c) for c in chunks) // max(len(chunks),1)} chars")
        await ctx.set("chunk_time_ms", elapsed)
        return ChunkedEvent(chunks=chunks, chunk_count=len(chunks), chunk_time_ms=elapsed)

    # Step 3 — Embed chunks
    @step
    async def embed(self, ctx: Context, ev: ChunkedEvent) -> EmbeddedEvent:
        with StepTimer("EMBED") as t:
            docs    = [Document(text=c) for c in ev.chunks]
            index   = VectorStoreIndex.from_documents(docs, embed_model=self.embed)
            doc_ids = list(index.docstore.docs.keys())
            elapsed = t.elapsed_ms()

        print(f"  🧠 Embedded: {len(ev.chunks)} chunks")
        print(f"  🧠 Doc IDs stored: {len(doc_ids)}")
        await ctx.set("index",         index)
        await ctx.set("embed_time_ms", elapsed)
        return EmbeddedEvent(
            chunks=ev.chunks,
            embed_time_ms=elapsed,
            doc_ids=doc_ids,
        )

    # Step 4 — Store and generate summary report
    @step
    async def store(self, ctx: Context, ev: EmbeddedEvent) -> StopEvent:
        with StepTimer("STORE") as t:
            # Retrieve timing stats from context
            parse_time = await ctx.get("parse_time_ms", default=0)
            chunk_time = await ctx.get("chunk_time_ms", default=0)
            orig_len   = await ctx.get("original_length", default=0)

            total_time = parse_time + chunk_time + ev.embed_time_ms + 5  # +5 for store

            # Generate a quick summary using LLM
            sample_text = " ".join(ev.chunks[:3])
            summary = await self.llm.acomplete(
                f"Summarize this document in 2 sentences:\n{sample_text}"
            )
            elapsed = t.elapsed_ms()

        # Build observability report
        report = (
            "\n" + "=" * 60 + "\n"
            "  📊 DOCUMENT PROCESSING — OBSERVABILITY REPORT\n"
            + "=" * 60 + "\n\n"
            "  PIPELINE METRICS:\n"
            f"  {'Step':<20} {'Time (ms)':>10}\n"
            f"  {'-'*30}\n"
            f"  {'Parse':<20} {parse_time:>10.1f}\n"
            f"  {'Chunk':<20} {chunk_time:>10.1f}\n"
            f"  {'Embed':<20} {ev.embed_time_ms:>10.1f}\n"
            f"  {'Store':<20} {elapsed:>10.1f}\n"
            f"  {'-'*30}\n"
            f"  {'TOTAL':<20} {total_time:>10.1f}\n\n"
            "  DOCUMENT STATS:\n"
            f"  Original length : {orig_len} chars\n"
            f"  Chunks created  : {len(ev.chunks)}\n"
            f"  Embeddings stored: {len(ev.doc_ids)}\n\n"
            "  ✅ STATUS: Successfully processed and stored\n\n"
            "  DOCUMENT SUMMARY:\n"
            f"  {summary}\n"
            + "=" * 60
        )

        print("\n[STORE] ✅ Document stored successfully")
        return StopEvent(result=report)


# ── Draw Workflow Diagrams ────────────────────────────────────

def visualize_workflow():
    """Generate workflow visualizations (requires pyvis)."""
    try:
        workflow = ObservableDocWorkflow(timeout=120)
        workflow.draw_all_possible_flows(filename="workflow_all_flows.html")
        print("✅ Saved: workflow_all_flows.html (open in browser)")
    except Exception as e:
        print(f"⚠️  Visualization skipped: {e}")
        print("   Install pyvis: pip install pyvis")


# ── Entry Point ───────────────────────────────────────────────

async def main():
    # Try to generate workflow diagram
    visualize_workflow()

    sample_document = """
    Artificial Intelligence is transforming industries worldwide. Machine learning
    algorithms can now detect cancer earlier than human doctors. Natural language
    processing enables chatbots to hold meaningful conversations. Computer vision
    systems guide autonomous vehicles through complex environments. The economic
    impact of AI is expected to reach $15 trillion by 2030. However, AI also raises
    concerns about job displacement, privacy, and algorithmic bias. Governments are
    working on regulatory frameworks to ensure AI is developed responsibly. Companies
    investing in AI today will likely hold competitive advantages in the future.
    Ethical AI development requires diverse teams, transparent models, and ongoing
    monitoring. The collaboration between humans and AI will define the next era of
    innovation and productivity across every sector of the global economy.
    """

    print("\n" + "=" * 60)
    print("  🔍 STARTING OBSERVABLE DOCUMENT PROCESSING PIPELINE")
    print("=" * 60)

    workflow = ObservableDocWorkflow(timeout=120, verbose=True)
    result   = await workflow.run(document_text=sample_document)

    # After run — draw execution path
    try:
        workflow.draw_most_recent_execution(filename="workflow_last_run.html")
        print("\n✅ Saved: workflow_last_run.html (open in browser to see execution path)")
    except Exception:
        pass

    print(result)


if __name__ == "__main__":
    asyncio.run(main())
