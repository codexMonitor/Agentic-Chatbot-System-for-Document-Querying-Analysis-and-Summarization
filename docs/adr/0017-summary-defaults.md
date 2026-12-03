# ADR-0017: Use the lowest-cost rated summary settings by default

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

The T5.3 cost study compared the existing summarization defaults with group size 16 and reference
skipping. The measured group-size-16 run with the improved prompts still had accuracy concerns, so
the best-rated run was the group-size-16 run with reference skipping enabled.

## Decision

Set `DOC_AGENT_SUMMARIZE_GROUP_SIZE` to 16 and
`DOC_AGENT_SUMMARIZE_SKIP_REFERENCES` to true by default. Keep all other summarization settings
unchanged.

## Evidence

The recorded baseline used 129 LLM calls, 26,521 input tokens, 8,394 output tokens, and an estimated
cost of $0.0289413. Its summary ratings were coverage 4/5, accuracy 4/5, and readability 4/5.

The group-size-16, skip-references run used 93 calls (28% fewer), 28,625 input tokens and 7,810
output tokens, with an estimated cost of $0.0281125 (about 2.9% lower). Its ratings were coverage
4/5, accuracy 5/5, and readability 4/5; the rater found no wrong claims. The notes record that it
missed the four-orders claim, 0.29 MeV/µm, and the CPA analogy.

## Consequences

Summarization makes fewer calls in the measured run, with a modestly lower estimated cost and a
better rated accuracy, at the expense of some omitted details. Each setting was evaluated in a
single run, so these results are suggestive rather than statistically conclusive. Existing cost-study
rows were produced with the prior defaults where their commands did not override those values.
