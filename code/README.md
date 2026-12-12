# HackerRank Orchestrate December 2026 — Campaign Planning Agent & Evaluator

## Architecture Overview

This solution implements an LLM- and vision-driven campaign budget allocation agent paired with a deterministic + LLM-judge evaluator:

1. **Read-Only Indexed Evidence Store (`orchestrate/db.py`):** Loads the 30 campaign briefs and 8 SQLite databases (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`), enforcing strict `<= as_of` visibility and distinguishing active `effective_on <= as_of` limits from future scheduled releases (`effective_on > as_of`).
2. **Multimodal Media Extractor (`orchestrate/media.py`):** Resolves single images, newline-delimited carousels, percentage top-crops (for placement rules), and timestamped `.mp4` keyframes + audio presence metadata via `PyAV` (`av`) and `Pillow` (`PIL`), without requiring external `ffmpeg` binaries.
3. **Deterministic Math & Constraint Verifier (`orchestrate/calculator.py`, `orchestrate/schemas.py`):** Performs all rate math, sensitivity shifts, unresolved-cohort uncertainty bounds, `floor()` block and net-value projections, A/B test cost/capacity/date feasibility arithmetic, strict budget/scope/ad/shared cap reconciliation, and `output.csv` UTF-8/LF JSON validation.
4. **Cached Multi-Turn LLM + Vision Planner (`orchestrate/agent.py`, `orchestrate/llm.py`, `main.py`):** Runs a `temperature=0.0` tool-using model across `gemini`, `openai`, or `anthropic` providers with SHA-256 disk caching, deterministic tool verification, automated constraint repair retries, per-case trace capture (`evaluation/traces/<case_id>.json`), and exact token/cost tracking (`evaluation/usage_report.md`).
5. **Three-Pillar Evaluator (`evaluation/checks.py`, `evaluation/main.py`):** Independently audits each case across **Evidence** (scope coverage, cutoff leak-freedom, valid citations), **Reasoning** (metric recomputation, comparison validity, plus LLM-as-judge over A/B confounding and creative claims), and **Decision** (schema, eligibility, caps, budget sum, and raw guardrail checks), outputting honest per-case verdicts and failure breakdowns to `evaluation/evaluation.md`.

## Setup

Install Python 3.10+ dependencies from inside `code/` (or repo root):

```bash
pip install -r code/requirements.txt
```

Configure credentials in a repository-root `.env` file (never commit or include `.env` inside `code.zip`; see `.env.example`):

```bash
ORCHESTRATE_PROVIDER=gemini
ORCHESTRATE_MODEL=gemini-2.5-flash
ORCHESTRATE_VISION_MODEL=gemini-2.5-flash
ORCHESTRATE_JUDGE_MODEL=gemini-2.5-flash
ORCHESTRATE_TEMPERATURE=0.0
GEMINI_API_KEY=<your-key>
```

## Run Commands

From the repository root (note: on Windows use `python`; on macOS/Linux use `python3`):

```bash
# Run full scored dataset -> writes output.csv at repository root and evaluation/usage_report.md
python3 code/main.py

# Run evaluator -> writes evaluation/evaluation.md
python3 code/evaluation/main.py

# Run test suite
python3 -m pytest code/tests -v
```

When run directly from an extracted `code.zip` archive placed next to `dataset/`:

```bash
python main.py
python evaluation/main.py
python -m pytest tests -v
```

## Comparisons, Reproducibility & Cost Notes

- **A/B Comparison Handling:** Completed comparisons are parsed with attention to `assignment_method`, `changed_element`, `held_fixed`, multi-delivery arm pooling validity, and `reported_on <= as_of`. Proposed tests isolate one variable, hold confounds fixed, and evaluate budget and deadline feasibility deterministically when quoted.
- **Reproducibility & Caching:** Prompts and tool parameters run at `temperature=0.0` and cache responses on disk by SHA-256 hash of system prompt, messages, model config, and media frame bytes. Multi-turn LLM reasoning retains slight inherent provider nondeterminism on uncached live calls; deterministic math, cap enforcement, and JSON verification ensure constraint consistency across runs.
