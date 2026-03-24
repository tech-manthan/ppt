# ============================================================
# PROJECT 2: Custom Events — Resume Screener
# Concept: Pydantic Event models, typed data passing between steps
# ============================================================
# pip install llama-index llama-index-llms-openai
# Set OPENAI_API_KEY in your environment

import json
from typing import List
from llama_index.core.workflow import (
    Workflow,
    StartEvent,
    StopEvent,
    step,
    Event,
)
from llama_index.llms.openai import OpenAI


# ── Custom Events ─────────────────────────────────────────────

class SkillsExtractedEvent(Event):
    """Carries extracted candidate skills."""
    candidate_skills: List[str]
    resume_text: str
    job_description: str


class MatchScoreEvent(Event):
    """Carries match score and matched/missing skills."""
    score: float                   # 0.0 – 1.0
    matched_skills: List[str]
    missing_skills: List[str]
    resume_text: str


# ── Workflow ──────────────────────────────────────────────────

class ResumeScreenerWorkflow(Workflow):
    """
    Flow:
      StartEvent (resume + JD)
        → [extract_skills]   → SkillsExtractedEvent
        → [match_skills]     → MatchScoreEvent
        → [generate_verdict] → StopEvent
    """

    llm = OpenAI(model="gpt-4o-mini")

    # Step 1 — Extract skills from the resume
    @step
    async def extract_skills(self, ev: StartEvent) -> SkillsExtractedEvent:
        resume: str = ev.get("resume_text", "")
        jd: str     = ev.get("job_description", "")
        print("[Step 1] Extracting skills from resume...")

        prompt = (
            "Extract a list of technical and soft skills from the resume below. "
            "Return ONLY a JSON array of strings, no extra text.\n\n"
            f"Resume:\n{resume}"
        )
        response = await self.llm.acomplete(prompt)
        raw = str(response).strip().strip("```json").strip("```").strip()

        try:
            skills: List[str] = json.loads(raw)
        except json.JSONDecodeError:
            skills = [s.strip() for s in raw.split(",") if s.strip()]

        print(f"[Step 1] Extracted {len(skills)} skills: {skills}")
        return SkillsExtractedEvent(
            candidate_skills=skills,
            resume_text=resume,
            job_description=jd,
        )

    # Step 2 — Match skills against the JD
    @step
    async def match_skills(self, ev: SkillsExtractedEvent) -> MatchScoreEvent:
        print("[Step 2] Matching skills against job description...")

        prompt = (
            "Given the candidate skills and job description below, return a JSON object with:\n"
            '  "score": float 0-1,\n'
            '  "matched_skills": [...],\n'
            '  "missing_skills": [...]\n'
            "Return ONLY the JSON, no extra text.\n\n"
            f"Candidate skills: {ev.candidate_skills}\n\n"
            f"Job Description:\n{ev.job_description}"
        )
        response = await self.llm.acomplete(prompt)
        raw = str(response).strip().strip("```json").strip("```").strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"score": 0.5, "matched_skills": [], "missing_skills": []}

        print(f"[Step 2] Match score: {data.get('score', 0):.0%}")
        return MatchScoreEvent(
            score=float(data.get("score", 0)),
            matched_skills=data.get("matched_skills", []),
            missing_skills=data.get("missing_skills", []),
            resume_text=ev.resume_text,
        )

    # Step 3 — Generate hire / reject verdict
    @step
    async def generate_verdict(self, ev: MatchScoreEvent) -> StopEvent:
        print("[Step 3] Generating verdict...")

        verdict = "HIRE ✅" if ev.score >= 0.6 else "REJECT ❌"
        prompt = (
            f"The candidate has a skill match score of {ev.score:.0%}.\n"
            f"Matched skills: {ev.matched_skills}\n"
            f"Missing skills: {ev.missing_skills}\n\n"
            "Write a short 2-3 sentence recruiter note explaining the verdict."
        )
        note = await self.llm.acomplete(prompt)

        result = (
            "\n" + "=" * 50 + "\n"
            f"  VERDICT: {verdict}  (Score: {ev.score:.0%})\n"
            + "=" * 50 + "\n"
            f"Matched : {', '.join(ev.matched_skills) or 'None'}\n"
            f"Missing : {', '.join(ev.missing_skills) or 'None'}\n\n"
            f"Recruiter Note:\n{note}\n"
            + "=" * 50
        )
        return StopEvent(result=result)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    resume_text = """
    John Doe — Software Engineer
    Skills: Python, FastAPI, PostgreSQL, Docker, Git, REST APIs, Agile
    Experience: 3 years building backend services at a fintech startup.
    Built microservices using FastAPI and deployed on AWS using Docker.
    """

    job_description = """
    We are looking for a Backend Engineer with:
    - Python, FastAPI or Django
    - PostgreSQL or MySQL
    - Docker & Kubernetes
    - AWS or GCP experience
    - CI/CD pipelines (GitHub Actions)
    - Strong communication skills
    - Agile methodology experience
    """

    workflow = ResumeScreenerWorkflow(timeout=60, verbose=True)
    result = await workflow.run(
        resume_text=resume_text,
        job_description=job_description,
    )
    print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
