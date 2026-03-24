# ============================================================
# PROJECT 4: Loops & Feedback — Code Generator + Self-Debugger
# Concept: A step re-emits to itself for iterative refinement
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

class CodeGeneratedEvent(Event):
    """Carries generated code to the test runner."""
    code: str
    attempt: int


class TestResultEvent(Event):
    """Carries test pass/fail result back."""
    passed: bool
    code: str
    error: str
    attempt: int


# ── Workflow ──────────────────────────────────────────────────

MAX_RETRIES = 3

class CodeDebuggerWorkflow(Workflow):
    """
    Flow:
      StartEvent (task)
        → [generate_code]  → CodeGeneratedEvent
        → [run_tests]      → TestResultEvent
            if fail & retries left → loops back to generate_code
            if pass               → StopEvent
            if max retries hit    → StopEvent (best attempt)
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Generate (or fix) code
    @step
    async def generate_code(self, ctx: Context, ev: StartEvent | TestResultEvent) -> CodeGeneratedEvent:
        if isinstance(ev, StartEvent):
            task    = ev.get("task", "")
            attempt = 1
            error   = ""
            await ctx.set("task", task)
            print(f"[Attempt {attempt}] Generating code for: {task}")
        else:
            task    = await ctx.get("task")
            attempt = ev.attempt + 1
            error   = ev.error
            print(f"[Attempt {attempt}] Fixing code. Error was:\n  {error}")

        if isinstance(ev, TestResultEvent) and error:
            prompt = (
                f"The following Python code failed with error:\n{error}\n\n"
                f"Code:\n{ev.code}\n\n"
                "Fix the code. Return ONLY the corrected Python code, no explanation."
            )
        else:
            prompt = (
                f"Write a Python function for this task: {task}\n"
                "Include a simple test at the bottom using assert statements. "
                "Return ONLY the Python code, no explanation."
            )

        response = await self.llm.acomplete(prompt)
        code = str(response).strip().strip("```python").strip("```").strip()
        print(f"[Attempt {attempt}] Code generated ({len(code)} chars)")
        return CodeGeneratedEvent(code=code, attempt=attempt)

    # Step 2 — Run tests by executing the code
    @step
    async def run_tests(self, ev: CodeGeneratedEvent) -> TestResultEvent | StopEvent:
        print(f"[Attempt {ev.attempt}] Running tests...")
        try:
            exec_globals: dict = {}
            exec(ev.code, exec_globals)          # actually run the code
            print(f"[Attempt {ev.attempt}] ✅ Tests PASSED!")
            return TestResultEvent(
                passed=True, code=ev.code, error="", attempt=ev.attempt
            )
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            print(f"[Attempt {ev.attempt}] ❌ Tests FAILED: {error_msg}")
            return TestResultEvent(
                passed=False, code=ev.code, error=error_msg, attempt=ev.attempt
            )

    # Step 3 — Decide: loop back or finish
    @step
    async def evaluate(self, ev: TestResultEvent) -> StartEvent | StopEvent:
        if ev.passed:
            result = (
                "\n" + "=" * 50 + "\n"
                f"  ✅ SUCCESS on attempt {ev.attempt}/{MAX_RETRIES}\n"
                + "=" * 50 + "\n"
                + ev.code + "\n"
                + "=" * 50
            )
            return StopEvent(result=result)

        if ev.attempt >= MAX_RETRIES:
            result = (
                "\n" + "=" * 50 + "\n"
                f"  ⚠️  MAX RETRIES ({MAX_RETRIES}) REACHED. Best attempt:\n"
                + "=" * 50 + "\n"
                + ev.code + "\n"
                + f"Last error: {ev.error}\n"
                + "=" * 50
            )
            return StopEvent(result=result)

        # Loop back — re-trigger generate_code with the failed TestResultEvent
        print(f"[Evaluate] Retrying... ({ev.attempt}/{MAX_RETRIES})")
        return ev   # re-emit TestResultEvent → generate_code picks it up


# ── Entry Point ───────────────────────────────────────────────

async def main():
    workflow = CodeDebuggerWorkflow(timeout=120, verbose=True)
    result = await workflow.run(
        task="Write a function that returns the nth Fibonacci number recursively, "
             "with memoization. Test it with fib(10) == 55 and fib(0) == 0."
    )
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
