# ============================================================
# PROJECT 9: Stateful Workflow — Multi-Turn Customer Support
# Concept: Context (ctx.set / ctx.get) for shared state across steps
# ============================================================
# pip install llama-index llama-index-llms-openai
# Set OPENAI_API_KEY in your environment

from typing import List, Dict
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

class IntentEvent(Event):
    user_message: str
    intent: str       # e.g. "billing", "technical", "returns", "general"


class HistoryLoadedEvent(Event):
    user_message: str
    intent: str
    history: List[Dict]


# ── Workflow ──────────────────────────────────────────────────

class CustomerSupportWorkflow(Workflow):
    """
    Stateful multi-turn support chatbot.
    Context persists across multiple .run() calls via ctx.

    Flow each turn:
      StartEvent (user message)
        → [understand_intent]  → stores intent in ctx → IntentEvent
        → [fetch_history]      → loads past ctx       → HistoryLoadedEvent
        → [generate_response]  → stores response in ctx → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Understand user intent
    @step
    async def understand_intent(self, ctx: Context, ev: StartEvent) -> IntentEvent:
        user_message: str = ev.get("message", "")
        print(f"\n[Step 1] Classifying intent for: '{user_message}'")

        response = await self.llm.acomplete(
            "Classify this customer support message into ONE category:\n"
            "billing | technical | returns | shipping | general\n\n"
            f"Message: {user_message}\n\n"
            "Return ONLY the category word, nothing else."
        )
        intent = str(response).strip().lower()
        print(f"[Step 1] Intent: {intent}")

        # Store current message in context
        await ctx.set("current_message", user_message)

        # Increment turn count
        turn = await ctx.get("turn_count", default=0)
        await ctx.set("turn_count", turn + 1)

        return IntentEvent(user_message=user_message, intent=intent)

    # Step 2 — Load conversation history from context
    @step
    async def fetch_history(self, ctx: Context, ev: IntentEvent) -> HistoryLoadedEvent:
        history: List[Dict] = await ctx.get("conversation_history", default=[])
        turn: int = await ctx.get("turn_count", default=1)
        print(f"[Step 2] Loaded {len(history)} past messages (turn #{turn})")
        return HistoryLoadedEvent(
            user_message=ev.user_message,
            intent=ev.intent,
            history=history,
        )

    # Step 3 — Generate response using full context
    @step
    async def generate_response(self, ctx: Context, ev: HistoryLoadedEvent) -> StopEvent:
        print(f"[Step 3] Generating response (intent: {ev.intent})...")

        # Build conversation history string
        history_str = ""
        for msg in ev.history[-6:]:   # last 6 messages for context window
            role    = msg["role"].upper()
            content = msg["content"]
            history_str += f"{role}: {content}\n"

        # Intent-specific system instruction
        intent_instructions = {
            "billing":   "You are a billing support specialist. Be precise about charges and refunds.",
            "technical": "You are a technical support engineer. Give clear troubleshooting steps.",
            "returns":   "You are a returns specialist. Follow the 30-day return policy.",
            "shipping":  "You are a shipping support agent. Provide tracking info and timelines.",
            "general":   "You are a friendly customer support agent. Be helpful and concise.",
        }
        system_note = intent_instructions.get(ev.intent, intent_instructions["general"])

        prompt = (
            f"{system_note}\n\n"
            f"Conversation so far:\n{history_str}\n"
            f"CUSTOMER: {ev.user_message}\n\n"
            "Provide a helpful, concise response (2-4 sentences)."
        )
        response = await self.llm.acomplete(prompt)
        response_text = str(response)

        # Save this turn to history in context
        history: List[Dict] = await ctx.get("conversation_history", default=[])
        history.append({"role": "customer", "content": ev.user_message})
        history.append({"role": "agent",    "content": response_text})
        await ctx.set("conversation_history", history)

        # Save last intent
        await ctx.set("last_intent", ev.intent)

        return StopEvent(result=response_text)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    """
    Simulates a multi-turn customer support conversation.
    The workflow is run multiple times, sharing context between turns.
    """
    workflow = CustomerSupportWorkflow(timeout=60, verbose=False)

    # Simulate a multi-turn conversation
    conversation = [
        "Hi, I was charged twice for my subscription last month.",
        "My order number is #45231. Can you check the duplicate charge?",
        "When will I get the refund?",
        "Also, my app keeps crashing after the latest update.",
        "I'm on iPhone 14, iOS 17. The crash happens when I open settings.",
    ]

    print("\n" + "=" * 60)
    print("  💬 MULTI-TURN CUSTOMER SUPPORT CHAT")
    print("=" * 60)

    for turn, user_msg in enumerate(conversation, 1):
        print(f"\n[Turn {turn}] 👤 Customer: {user_msg}")
        response = await workflow.run(message=user_msg)
        print(f"[Turn {turn}] 🤖 Agent: {response}")

    # Show full context state at end
    history = await workflow.ctx.get("conversation_history", default=[])
    total_turns = await workflow.ctx.get("turn_count", default=0)

    print("\n" + "=" * 60)
    print(f"  📊 SESSION SUMMARY: {total_turns} turns, {len(history)} messages stored")
    print("=" * 60)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
