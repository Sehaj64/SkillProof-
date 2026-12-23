# SkillProof AI — Claim-to-Proof Assessment

SkillProof is a Streamlit prototype built for the Deccan AI Catalyst 2026 Hackathon. It compares a job description with resume evidence, interviews candidates on selected skills, surfaces possible gaps, and produces a structured learning roadmap.

**[Live app](https://aiagent0.streamlit.app/)** · [Demo video](https://www.loom.com/share/83e6136416f2475b91af3ea8d307d8dd)

## Low-credit workflow

1. Upload or paste a JD and resume, or run the built-in sample.
2. Extract skills locally. Up to five interview skills are prioritized.
3. Start the local interview (works without API keys).
4. Score the conversation and inspect the claim-to-proof ledger, local roadmap and Markdown report.
5. Optionally enable Gemini assistance for contextual questions and one batched answer audit. Gemini-generated roadmaps and reviewer notes require explicit clicks.

Local mode costs **zero Gemini requests**. The optional Gemini interview makes at most five question requests plus one batch audit per completed five-question run, excluding deliberate restarts and separately requested roadmap/reviewer calls. Questions and audit results are retained in session state. Provider errors fall back to the local workflow.

## Scoring

The component caps sum to exactly 100:
- Resume evidence: 25
- Answer quality: 45
- Practical depth: 20
- Evidence clarity/confidence: 10

Scores are heuristic or AI-assisted indicators, **not validated measures of job performance**. Resume claims, spoken/written answers, and AI judgments are not independently verified proof. Human reviewers should check artifacts and source evidence; do not use scores as an automatic hiring decision. The ROI dashboard uses user-configured assumptions and reports answer coverage, not unmeasured accuracy gains.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional: set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in the environment or Streamlit secrets for Gemini assistance. The configured default model is Gemini 2.5 Flash. Do not commit secrets. Only submit consented or synthetic data: optional AI requests send limited skill, resume evidence and answer context to Google.

## Tests

```bash
python -m unittest discover -s tests -p 'test_low_credit.py'
```

These tests exercise local rubric bounds, a sample assessment, answer coverage and mocked batched audits without consuming API quota. Live provider behavior is not covered by these tests.
