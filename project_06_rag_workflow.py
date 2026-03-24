# ============================================================
# PROJECT 6: RAG Workflow — Company Policy Q&A
# Concept: Full control over Retrieval-Augmented Generation steps
# ============================================================
# pip install llama-index llama-index-llms-openai llama-index-embeddings-openai
# Set OPENAI_API_KEY in your environment

from typing import List
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
    Context,
)
from llama_index.core import VectorStoreIndex, Document
from llama_index.core.schema import NodeWithScore
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding


# ── Custom Events ─────────────────────────────────────────────

class QueryEmbeddedEvent(Event):
    query: str


class DocsRetrievedEvent(Event):
    query: str
    nodes: List[NodeWithScore]


class RankedDocsEvent(Event):
    query: str
    nodes: List[NodeWithScore]   # top-k after reranking


# ── Workflow ──────────────────────────────────────────────────

class PolicyQAWorkflow(Workflow):
    """
    Flow:
      StartEvent (question)
        → [embed_query]      → QueryEmbeddedEvent
        → [retrieve_docs]    → DocsRetrievedEvent (top-k chunks)
        → [rerank]           → RankedDocsEvent (filtered best chunks)
        → [generate_answer]  → StopEvent (answer + citations)
    """

    llm   = OpenAI(model="gpt-4o-mini")
    embed = OpenAIEmbedding()

    def __init__(self, documents: List[Document], **kwargs):
        super().__init__(**kwargs)
        # Build the vector index at startup
        print("[Init] Building vector index...")
        self.index = VectorStoreIndex.from_documents(
            documents, embed_model=self.embed
        )
        self.retriever = self.index.as_retriever(similarity_top_k=5)
        print("[Init] Index ready.")

    # Step 1 — Embed the query (marks start of RAG pipeline)
    @step
    async def embed_query(self, ctx: Context, ev: StartEvent) -> QueryEmbeddedEvent:
        question: str = ev.get("question", "")
        print(f"[Step 1] Received query: '{question}'")
        await ctx.set("question", question)
        # Embedding happens inside retriever, but we pass query forward
        return QueryEmbeddedEvent(query=question)

    # Step 2 — Retrieve relevant document chunks
    @step
    async def retrieve_docs(self, ev: QueryEmbeddedEvent) -> DocsRetrievedEvent:
        print(f"[Step 2] Retrieving top-5 chunks for: '{ev.query}'")
        nodes: List[NodeWithScore] = self.retriever.retrieve(ev.query)
        print(f"[Step 2] Retrieved {len(nodes)} chunks")
        return DocsRetrievedEvent(query=ev.query, nodes=nodes)

    # Step 3 — Rerank: keep only chunks above a score threshold
    @step
    async def rerank(self, ev: DocsRetrievedEvent) -> RankedDocsEvent:
        print(f"[Step 3] Reranking {len(ev.nodes)} chunks...")
        THRESHOLD = 0.3
        ranked = [n for n in ev.nodes if n.score and n.score >= THRESHOLD]

        # Fallback: keep top-2 if nothing passes threshold
        if not ranked:
            ranked = sorted(ev.nodes, key=lambda x: x.score or 0, reverse=True)[:2]

        ranked = ranked[:3]   # keep top-3
        print(f"[Step 3] {len(ranked)} chunks passed reranking")
        return RankedDocsEvent(query=ev.query, nodes=ranked)

    # Step 4 — Generate answer with citations
    @step
    async def generate_answer(self, ev: RankedDocsEvent) -> StopEvent:
        print("[Step 4] Generating answer with LLM...")

        context_str = "\n\n---\n\n".join(
            [f"[Source {i+1}]\n{n.node.get_content()}"
             for i, n in enumerate(ev.nodes)]
        )

        response = await self.llm.acomplete(
            f"Answer the question using ONLY the context below.\n"
            f"At the end, list which sources you used as [Source N].\n\n"
            f"Question: {ev.query}\n\n"
            f"Context:\n{context_str}"
        )

        result = (
            "\n" + "=" * 55 + "\n"
            f"  Q: {ev.query}\n"
            + "=" * 55 + "\n"
            + str(response) + "\n"
            + "=" * 55
        )
        return StopEvent(result=result)


# ── Sample Company Policy Documents ──────────────────────────

POLICY_DOCS = [
    Document(text="""
        Leave Policy:
        Employees are entitled to 20 days of paid annual leave per year.
        Leave must be applied at least 3 days in advance.
        Sick leave is 10 days per year and requires a medical certificate for absences over 2 days.
        Maternity leave is 26 weeks, paternity leave is 2 weeks.
    """),
    Document(text="""
        Work From Home Policy:
        Employees may work from home up to 3 days per week with manager approval.
        Home internet allowance of $50/month is provided.
        Employees must be reachable during core hours: 10am – 4pm local time.
        Equipment such as laptops is provided by the company.
    """),
    Document(text="""
        Code of Conduct:
        All employees must treat colleagues with respect and professionalism.
        Harassment or discrimination of any kind will result in immediate disciplinary action.
        Confidential company information must not be shared externally.
        Social media posts related to the company must be approved by PR.
    """),
    Document(text="""
        Expense Reimbursement Policy:
        Business travel expenses are reimbursed with valid receipts.
        Meal allowance is $40/day for domestic travel and $60/day for international.
        Flight bookings must be economy class unless travel exceeds 6 hours.
        Expense reports must be submitted within 30 days of travel.
    """),
    Document(text="""
        Performance Review Policy:
        Performance reviews are conducted bi-annually in June and December.
        Each employee sets 3-5 OKRs at the start of each review cycle.
        Ratings: Exceeds Expectations, Meets Expectations, Needs Improvement.
        Employees rated 'Needs Improvement' twice consecutively enter a PIP.
    """),
]


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = PolicyQAWorkflow(
        documents=POLICY_DOCS, timeout=120, verbose=True
    )

    questions = [
        "How many days of annual leave do I get?",
        "Can I work from home every day?",
        "What is the meal allowance for international travel?",
    ]

    for q in questions:
        result = await workflow.run(question=q)
        print(result)
        print()


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
