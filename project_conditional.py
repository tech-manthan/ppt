import asyncio
from typing import Union
from llama_index.core.workflow import (
    Workflow,
    Context,
    StartEvent,
    StopEvent,
    Event,
    step,
)
from llama_index.llms.openai import OpenAI

# ── EVENTS ────────────────────────────────────────────────────────────────────


class CodeGeneratedEvent(Event):
    code: str
    attempt: int  # which attempt we're on (1, 2, 3...)


class TestResultEvent(Event):
    code: str
    passed: bool
    errors: str  # empty string if passed
    attempt: int


# ── WORKFLOW ──────────────────────────────────────────────────────────────────


class CodeFixWorkflow(Workflow):

    llm = OpenAI(model="gpt-4o", temperature=0.2)

    # ── STEP 1: Generate (or regenerate) code ─────────────────────────────────
    @step
    async def generate_code(
        self, ctx: Context, ev: StartEvent | CodeGeneratedEvent
    ) -> CodeGeneratedEvent:

        # On the very first call, ev is a StartEvent
        if isinstance(ev, StartEvent):
            task = ev.task  # e.g. "write a function that reverses a string"
            attempt = 1
            error_ctx = ""
            await ctx.set("task", task)  # save original task for retry prompts
        else:
            # We're looping back after a failed test
            task = await ctx.get("task")
            attempt = ev.attempt + 1
            error_ctx = ev.code  # previous broken code, passed from TestResultEvent

        print(f"\n[generate_code] Attempt {attempt} …")

        if error_ctx:
            # Retry prompt — include the failing code + errors so the LLM can fix it
            prompt = (
                f"Task: {task}\n\n"
                f"Your previous solution failed the tests:\n```python\n{error_ctx}\n```\n\n"
                f"Errors:\n{await ctx.get('last_errors')}\n\n"
                "Please write a corrected Python solution. Return ONLY the code, no explanation."
            )
        else:
            prompt = (
                f"Task: {task}\n\n"
                "Write a clean Python solution. Return ONLY the code, no explanation."
            )

        response = await self.llm.acomplete(prompt)
        code = str(response).strip().strip("```python").strip("```").strip()

        return CodeGeneratedEvent(code=code, attempt=attempt)

    # ── STEP 2: Run tests ──────────────────────────────────────────────────────
    @step
    async def run_tests(self, ctx: Context, ev: CodeGeneratedEvent) -> TestResultEvent:

        print(f"[run_tests] Running tests on attempt {ev.attempt} …")

        passed, errors = _execute_and_test(ev.code)  # see helper below

        return TestResultEvent(
            code=ev.code,
            passed=passed,
            errors=errors,
            attempt=ev.attempt,
        )

    # ── STEP 3: Branch — loop or stop ──────────────────────────────────────────
    @step
    async def evaluate(
        self, ctx: Context, ev: TestResultEvent
    ) -> Union[CodeGeneratedEvent, StopEvent]:

        if ev.passed:
            print(f"[evaluate] ✅ Tests passed on attempt {ev.attempt}!")
            return StopEvent(result=ev.code)

        if ev.attempt >= 3:
            print(f"[evaluate] ❌ Max retries reached. Returning best effort.")
            return StopEvent(result=f"# FAILED after 3 attempts\n\n{ev.code}")

        print(f"[evaluate] ✗ Tests failed (attempt {ev.attempt}). Retrying …")
        print(f"  Errors: {ev.errors}")

        # Save errors into context so generate_code can read them on next loop
        await ctx.set("last_errors", ev.errors)

        # Send a CodeGeneratedEvent back → triggers generate_code again
        return CodeGeneratedEvent(code=ev.code, attempt=ev.attempt)


# ── HELPER: actually execute the generated code and test it ───────────────────


def _execute_and_test(code: str) -> tuple[bool, str]:
    """
    Runs the generated code and a simple test suite.
    Returns (passed: bool, errors: str).
    """
    namespace = {}
    try:
        exec(code, namespace)  # load the code
    except Exception as e:
        return False, f"Syntax/runtime error: {e}"

    # Define your test cases here
    test_cases = [
        ("hello", "olleh"),
        ("abcde", "edcba"),
        ("", ""),
        ("a", "a"),
    ]

    errors = []
    fn = namespace.get("reverse_string")  # the function we expect
    if fn is None:
        return False, "Function 'reverse_string' not found in generated code."

    for inp, expected in test_cases:
        try:
            result = fn(inp)
            if result != expected:
                errors.append(
                    f"reverse_string({inp!r}) → {result!r}, expected {expected!r}"
                )
        except Exception as e:
            errors.append(f"reverse_string({inp!r}) raised {e}")

    if errors:
        return False, "\n".join(errors)
    return True, ""


# ── RUN ───────────────────────────────────────────────────────────────────────


async def main():
    workflow = CodeFixWorkflow(timeout=120, verbose=False)

    result = await workflow.run(
        task="Write a Python function called `reverse_string(s: str) -> str` "
        "that returns the string reversed."
    )

    print("\n── Final Result ──────────────────────────────")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
# ```

# ---

# **How the branching works — step by step:**
# ```
# StartEvent(task=...)
#        │
#        ▼
# [generate_code]  ◄──────────────────────────────────────────────┐
#        │                                                         │
#        │  CodeGeneratedEvent(code, attempt)                      │
#        ▼                                                         │
# [run_tests]                                                      │
#        │                                                         │
#        │  TestResultEvent(code, passed, errors, attempt)         │
#        ▼                                                         │
# [evaluate] ──── passed=True  ──► StopEvent(result=code) ✅       │
#        │                                                         │
#        └────── passed=False                                      │
#                   │  attempt < 3  → CodeGeneratedEvent ──────────┘
#                   │  attempt >= 3 → StopEvent (best effort) ❌
