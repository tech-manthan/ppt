# ============================================================
# PROJECT 8: Multi-Agent Workflow — AI Content Marketing
# Concept: Orchestrator delegates to specialized sub-agents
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

class OrchestratorPlanEvent(Event):
    product: str
    audience: str
    plan: str


class ResearchDoneEvent(Event):
    research: str


class DraftReadyEvent(Event):
    blog_post: str


class KeywordsReadyEvent(Event):
    keywords: list
    meta_description: str


class CompileEvent(Event):
    """Triggered once all 3 sub-agents finish (fan-in)."""
    research: str
    blog_post: str
    keywords: list
    meta_description: str


# ── Workflow ──────────────────────────────────────────────────

class ContentMarketingWorkflow(Workflow):
    """
    Flow:
      StartEvent (product + audience)
        → [orchestrator]      → OrchestratorPlanEvent (fan-out)
        → [research_agent]    → ResearchDoneEvent     ─┐
        → [copywriter_agent]  → DraftReadyEvent        ├─ parallel
        → [seo_agent]         → KeywordsReadyEvent    ─┘
        → [compile_content]   (fan-in, waits for all 3) → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # ── Orchestrator ──────────────────────────────────────────
    @step
    async def orchestrator(self, ctx: Context, ev: StartEvent) -> OrchestratorPlanEvent:
        product: str  = ev.get("product", "")
        audience: str = ev.get("audience", "")

        await ctx.set("product", product)
        await ctx.set("audience", audience)
        await ctx.set("results_in", 0)

        print(f"[Orchestrator] Planning content for: {product} → {audience}")

        plan = await self.llm.acomplete(
            f"You are a content marketing orchestrator.\n"
            f"Product: {product}\nTarget Audience: {audience}\n\n"
            "Create a brief one-paragraph content strategy plan specifying:\n"
            "- Key message\n- Tone\n- Main topics to cover\n- SEO focus"
        )

        print(f"[Orchestrator] Plan created. Dispatching to 3 agents...")
        return OrchestratorPlanEvent(
            product=product, audience=audience, plan=str(plan)
        )

    # ── Sub-Agent 1: Research Agent ───────────────────────────
    @step
    async def research_agent(self, ev: OrchestratorPlanEvent) -> ResearchDoneEvent:
        print("[Research Agent] Researching target audience & market...")
        research = await self.llm.acomplete(
            f"You are a market research specialist.\n"
            f"Research the target audience for: {ev.product}\n"
            f"Audience: {ev.audience}\n"
            f"Content plan: {ev.plan}\n\n"
            "Provide:\n"
            "1. Audience pain points (3 points)\n"
            "2. Key market trends (2 trends)\n"
            "3. Competitor messaging gaps (1-2 points)\n"
            "Keep it concise and actionable."
        )
        print("[Research Agent] ✅ Done")
        return ResearchDoneEvent(research=str(research))

    # ── Sub-Agent 2: Copywriter Agent ─────────────────────────
    @step
    async def copywriter_agent(self, ev: OrchestratorPlanEvent) -> DraftReadyEvent:
        print("[Copywriter Agent] Writing blog post draft...")
        blog = await self.llm.acomplete(
            f"You are a professional copywriter.\n"
            f"Write a compelling blog post for: {ev.product}\n"
            f"Target audience: {ev.audience}\n"
            f"Content strategy: {ev.plan}\n\n"
            "Write a blog post with:\n"
            "- Catchy headline\n"
            "- Intro (2 sentences)\n"
            "- 3 main sections with headers\n"
            "- Call to action at the end\n"
            "Keep total length under 400 words."
        )
        print("[Copywriter Agent] ✅ Done")
        return DraftReadyEvent(blog_post=str(blog))

    # ── Sub-Agent 3: SEO Agent ────────────────────────────────
    @step
    async def seo_agent(self, ev: OrchestratorPlanEvent) -> KeywordsReadyEvent:
        print("[SEO Agent] Generating keywords and meta description...")
        import json

        seo_response = await self.llm.acomplete(
            f"You are an SEO specialist.\n"
            f"Product: {ev.product}, Audience: {ev.audience}\n\n"
            "Return ONLY a JSON object (no extra text) with:\n"
            '  "keywords": ["kw1", "kw2", "kw3", "kw4", "kw5"],\n'
            '  "meta_description": "Under 160 chars SEO description"\n'
        )
        raw = str(seo_response).strip().strip("```json").strip("```").strip()
        try:
            data = json.loads(raw)
        except Exception:
            data = {"keywords": ["AI", "automation", ev.product], "meta_description": f"Learn about {ev.product}."}

        print("[SEO Agent] ✅ Done")
        return KeywordsReadyEvent(
            keywords=data.get("keywords", []),
            meta_description=data.get("meta_description", "")
        )

    # ── Fan-in: Compile all results ───────────────────────────
    @step
    async def compile_content(
        self,
        ctx: Context,
        ev: ResearchDoneEvent | DraftReadyEvent | KeywordsReadyEvent,
    ) -> StopEvent | None:
        # Store each result as it arrives
        if isinstance(ev, ResearchDoneEvent):
            await ctx.set("research", ev.research)
        elif isinstance(ev, DraftReadyEvent):
            await ctx.set("blog_post", ev.blog_post)
        elif isinstance(ev, KeywordsReadyEvent):
            await ctx.set("keywords", ev.keywords)
            await ctx.set("meta_description", ev.meta_description)

        count = await ctx.get("results_in", default=0)
        count += 1
        await ctx.set("results_in", count)
        print(f"[Compile] Received {count}/3 results")

        if count < 3:
            return None

        # All 3 done — compile final content package
        print("[Compile] All agents done. Building content package...")
        research        = await ctx.get("research")
        blog_post       = await ctx.get("blog_post")
        keywords        = await ctx.get("keywords")
        meta_description= await ctx.get("meta_description")
        product         = await ctx.get("product")

        social_posts = await self.llm.acomplete(
            f"Write 3 social media posts (Twitter/LinkedIn/Instagram) "
            f"promoting: {product}\n"
            f"Based on this blog:\n{blog_post[:500]}...\n"
            f"Keywords: {keywords}"
        )

        output = (
            "\n" + "=" * 60 + "\n"
            f"  📦 CONTENT PACKAGE: {product.upper()}\n"
            + "=" * 60 + "\n\n"
            "📊 RESEARCH INSIGHTS:\n" + research + "\n\n"
            + "-" * 60 + "\n"
            "📝 BLOG POST:\n" + blog_post + "\n\n"
            + "-" * 60 + "\n"
            f"🔍 SEO KEYWORDS: {', '.join(keywords)}\n"
            f"📌 META DESC: {meta_description}\n\n"
            + "-" * 60 + "\n"
            "📱 SOCIAL MEDIA POSTS:\n" + str(social_posts) + "\n"
            + "=" * 60
        )
        return StopEvent(result=output)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = ContentMarketingWorkflow(timeout=180, verbose=True)
    result = await workflow.run(
        product="AI-powered project management tool",
        audience="startup founders and product managers"
    )
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
