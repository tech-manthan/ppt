# ============================================================
# PROJECT 5: Human-in-the-Loop — Email Draft Approval
# Concept: Workflow pauses for human review using InputRequiredEvent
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
    InputRequiredEvent,
    HumanResponseEvent,
)
from llama_index.llms.openai import OpenAI


# ── Custom Events ─────────────────────────────────────────────

class EmailDraftedEvent(Event):
    """Carries the AI-drafted email."""
    draft: str
    context: str


class EmailProcessedEvent(Event):
    """Carries the final processed email."""
    final_email: str
    action: str  # approved / edited / rejected


# ── Workflow ──────────────────────────────────────────────────

class EmailApprovalWorkflow(Workflow):
    """
    Flow:
      StartEvent (context + recipient)
        → [draft_email]       → InputRequiredEvent (PAUSE for human)
        → [human reviews]     → HumanResponseEvent
        → [process_response]  → EmailProcessedEvent / loops back
        → [send_email]        → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Draft the email
    @step
    async def draft_email(self, ctx: Context, ev: StartEvent) -> InputRequiredEvent:
        email_context: str = ev.get("email_context", "")
        recipient: str     = ev.get("recipient", "the recipient")

        await ctx.set("email_context", email_context)
        await ctx.set("recipient", recipient)
        await ctx.set("revision_count", 0)

        print("[Step 1] Drafting email with AI...")
        response = await self.llm.acomplete(
            f"Write a professional email to {recipient}.\n"
            f"Context: {email_context}\n\n"
            "Make it concise, warm, and professional."
        )
        draft = str(response)
        await ctx.set("current_draft", draft)

        print("\n" + "=" * 55)
        print("📧 AI-DRAFTED EMAIL:")
        print("=" * 55)
        print(draft)
        print("=" * 55)

        return InputRequiredEvent(
            prefix=(
                "\nPlease review the email draft above.\n"
                "Options:\n"
                "  1. Type 'approve' to send as-is\n"
                "  2. Type 'edit: <your changes>' to modify\n"
                "  3. Type 'reject: <reason>' to rewrite\n"
                "\nYour choice: "
            )
        )

    # Step 2 — Process human response
    @step
    async def process_response(
        self, ctx: Context, ev: HumanResponseEvent
    ) -> InputRequiredEvent | EmailProcessedEvent:
        response: str = ev.response.strip().lower()
        draft: str    = await ctx.get("current_draft")
        revision: int = await ctx.get("revision_count", default=0)

        if response == "approve":
            print("\n[Step 2] ✅ Email approved by human.")
            return EmailProcessedEvent(
                final_email=draft, action="approved"
            )

        elif response.startswith("edit:"):
            edit_instruction = ev.response[5:].strip()
            print(f"\n[Step 2] ✏️ Human requested edit: {edit_instruction}")

            revised = await self.llm.acomplete(
                f"Revise this email based on the instruction:\n"
                f"Instruction: {edit_instruction}\n\n"
                f"Original email:\n{draft}"
            )
            new_draft = str(revised)
            await ctx.set("current_draft", new_draft)
            await ctx.set("revision_count", revision + 1)

            print("\n" + "=" * 55)
            print(f"📧 REVISED EMAIL (revision #{revision + 1}):")
            print("=" * 55)
            print(new_draft)
            print("=" * 55)

            return InputRequiredEvent(
                prefix=(
                    "\nRevised draft shown above.\n"
                    "Options: 'approve', 'edit: <changes>', 'reject: <reason>'\n"
                    "Your choice: "
                )
            )

        elif response.startswith("reject:"):
            reason = ev.response[7:].strip()
            print(f"\n[Step 2] 🔄 Human rejected. Reason: {reason}")
            email_context = await ctx.get("email_context")
            recipient     = await ctx.get("recipient")

            rewritten = await self.llm.acomplete(
                f"Rewrite this email completely.\n"
                f"Original context: {email_context}\n"
                f"Recipient: {recipient}\n"
                f"Reason for rejection: {reason}\n"
                "Write a better version."
            )
            new_draft = str(rewritten)
            await ctx.set("current_draft", new_draft)

            print("\n" + "=" * 55)
            print("📧 REWRITTEN EMAIL:")
            print("=" * 55)
            print(new_draft)
            print("=" * 55)

            return InputRequiredEvent(
                prefix=(
                    "\nRewritten draft above.\n"
                    "Options: 'approve', 'edit: <changes>', 'reject: <reason>'\n"
                    "Your choice: "
                )
            )

        else:
            return InputRequiredEvent(
                prefix="Invalid option. Please type 'approve', 'edit: ...', or 'reject: ...':\n"
            )

    # Step 3 — Finalize and "send"
    @step
    async def send_email(self, ev: EmailProcessedEvent) -> StopEvent:
        print(f"\n[Step 3] Sending email (action: {ev.action})...")
        result = (
            "\n" + "=" * 55 + "\n"
            f"  ✅ EMAIL SENT  [{ev.action.upper()}]\n"
            + "=" * 55 + "\n"
            + ev.final_email + "\n"
            + "=" * 55
        )
        return StopEvent(result=result)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = EmailApprovalWorkflow(timeout=300, verbose=False)

    handler = workflow.run(
        email_context="Following up on our meeting last Tuesday about the Q3 product roadmap. "
                      "We need to schedule a follow-up call this week.",
        recipient="Sarah Johnson, Product Manager"
    )

    # Stream events — intercept InputRequiredEvent for human input
    async for event in handler.stream_events():
        if isinstance(event, InputRequiredEvent):
            human_input = input(event.prefix)
            handler.ctx.send_event(HumanResponseEvent(response=human_input))

    result = await handler
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
