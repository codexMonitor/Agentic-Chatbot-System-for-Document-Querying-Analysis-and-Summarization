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

## Result

Measured on 2026-12-11 at commit `52759d9`. The full tables are in
[llm-comparison.md](../llm-comparison.md).

| Metric | QA: Gemini | QA: Claude | Summary: Gemini | Summary: Claude |
|---|---:|---:|---:|---:|
| Questions | 14 | 14 | 1 | 1 |
| Intent accuracy | 0.857 | 0.857 | 1.000 | 1.000 |
| Key-fact answer rate | 0.936 | 0.962 | n/a | n/a |
| Key-fact context rate | 0.962 | 0.962 | n/a | n/a |
| Invalid citation rate | 0.000 | 0.000 | 0.000 | 0.000 |
| Median latency per question (ms) | 1,705 | 3,221 | 303,080 | 114,624 |
| Mean latency per question (ms) | 7,739 | 7,910 | 303,080 | 114,624 |
| LLM calls (retries included) | 29 (1) | 28 (0) | 92 (9) | 83 (0) |
| Input tokens | 16,517 | 23,114 | 29,534 | 48,491 |
| Output tokens | 2,326 | 9,812 | 8,587 | 39,313 |
| Thinking tokens reported | none | 4,200 | none | 21,703 |
| Estimated cost, chat LLM only (USD) | 0.010770 | 0.007217 | 0.030328 | 0.024506 |

Models: `gemini-3.5-flash-lite` and `claude-haiku-5-5`.

On this question set the two models scored about the same: the only key-fact difference is one fact
in question 08. Claude's estimated cost was lower in both runs, although it used more tokens. No
default is changed.

Caveats:

- Each result is a single run, so small differences are not conclusive. The summary columns are one
  run each on one question, and nobody has rated the summaries yet.
- Latency is not comparable: Gemini ran on the free tier and Claude on a paid account. Both question
  runs also wait on Gemini embeddings; question 06 hit an embedding retry in both and took 28,252 ms
  (Gemini) and 49,264 ms (Claude), which distorts the means.
- Gemini reported no thinking tokens, which means unknown rather than zero, so its cost may be
  understated. Claude's thinking is included in its output tokens and cost.
