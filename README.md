# SkillProof AI — Claim-to-Proof Assessment

SkillProof is a Streamlit prototype built for the Deccan AI Catalyst 2026 Hackathon. It compares a job description with resume evidence, interviews candidates on selected skills, surfaces possible gaps, and produces a structured learning roadmap.

**[Live app](https://aiagent0.streamlit.app/)** · [Demo video](https://www.loom.com/share/83e6136416f2475b91af3ea8d307d8dd)

## Low-credit workflow

1. Upload or paste a JD and resume, or run the built-in sample.
2. Extract skills locally. Up to five interview skills are prioritized.
3. Start the local interview (works without API keys).
4. Score the conversation and inspect the claim-to-proof ledger, local roadmap and Markdown report.
5. Optionally enable Gemini assistance for one batched contextual question set and one batched answer audit. Gemini-generated roadmaps and reviewer notes require explicit clicks.

Local mode costs **zero Gemini requests**. A completed Gemini interview normally uses **two generation requests**: one for all five contextual questions and one for the exact questions and submitted answers. A repeated score, normal Streamlit rerun or restart of an unchanged question set does not repeat successful calls. An optional connection test, AI roadmap and reviewer use one separate request each. There are no automatic retries or background API calls. The app allows ten request attempts per browser session (not a global provider quota or billing cap). Provider errors pause Gemini when appropriate and fall back to the local workflow.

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

Optional: set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in the environment or Streamlit secrets for Gemini assistance. The default is the stable, cost-focused `gemini-3.5-flash-lite` model, configurable through `GEMINI_MODEL` or sidebar settings. The previous `gemini-2.5-flash` ID is migrated to the replacement model. In the sidebar, enable Gemini assistance, enter a session key if no hosted key is configured, and click **Test Gemini connection** for a tiny real generation check. If authentication, model access, quota, or connectivity fail, the sidebar explains the problem and the local flow remains usable. No API key is sent in URL query parameters. Do not commit secrets. Only submit consented or synthetic data: optional AI requests send limited skill, resume evidence and answer context to Google.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Tests cover local rubric bounds, sample assessment and input invalidation, the REST request format, safe provider failure handling, mocked questions and batched evaluations, and Streamlit reruns. They do not consume Gemini quota. Use the sidebar connection test to confirm live model access with your own project.

