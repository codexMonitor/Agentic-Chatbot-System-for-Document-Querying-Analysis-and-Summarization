# ADR-0020: LLM comparison method

- **Status:** Accepted for T5.8
- **Date:** 2026-12-11

## Context

The outline asks for a comparison of different LLMs on the same documents and questions. Gemini and
Claude are both available as chat providers (ADR-0014), and the evaluation runner already measures
quality, latency, calls, tokens and cost (ADR-0012). A fair comparison must change the chat model
and nothing else.

## Decision

- Run the existing evaluation once per model with `--provider` and `--model`. Both options select
  only the chat LLM; the embedding provider and model come from the settings and stay fixed.
- Record the conditions in each results file: provider, model, embedding model, commit, whether
  tracked files were changed, checksums of the dataset and documents, chunk size, `k`, and the
  provider's output cap.
- Generate `docs/llm-comparison.md` offline with `scripts/compare_llms.py`. It refuses runs whose
  recorded conditions differ, or were never recorded, unless `--allow-mismatch` is given; the
  differences are then printed and written into the report.
- Compare estimated cost for the chat LLM only. A missing price or token count stays `n/a`.
- Record thinking tokens separately (`thinking_tokens`, `thinking_tokens_reported_calls`) without
  changing the existing token or cost fields. `llm_estimated_cost_with_thinking_usd` adds Gemini's
  reported thinking tokens at the output price; for Claude it equals `llm_estimated_cost_usd`. It
  is null for Gemini when no call reported a count, and a lower bound when only some did.
- Compare summarization separately, on the single cost-study question with the ADR-0017 defaults.
- Do not use `--judge`: it uses the Gemini chat model, which would judge its own answers.

## Consequences

- Older results files cannot be compared without `--allow-mismatch`, because they do not record
  these conditions.
- Both runs must use the same commit. Untracked files, such as the first run's results, are ignored.
- The comparison covers the models as this application calls them, not the models in general.
  Known differences in those calls:
  - Claude output is capped at 8192 tokens per call (raised from 1024, which would have cut off
    long analysis answers); Gemini calls set no cap.
  - Claude Haiku 5.5 thinks by default and its thinking counts towards that cap and as output
    tokens. Gemini thinking tokens, if any, are not included in the recorded output tokens, so raw
    output tokens are not directly comparable.
  - The providers count tokens differently, and latency includes rate-limit waits.
- Each model is run once, so small differences are not conclusive.
