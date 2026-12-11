  | Date | Change | Hypothesis | Metrics before | Metrics after | Decision |
  |---|---|---|---|---|---|
  | 2026-11-13 | k: 4 → 8 | More context improves answers | key facts: answer 0.936, context 0.962; 4.9 chunks | same scores; 9.7 chunks (about 2x context) | revert |
  | 2026-11-13 | chunk size: 500 → 800 | Bigger chunks keep facts together | key facts: answer 0.936; about 2,400 context chars | answer 0.962 (+1 fact, within noise); about 3,900 chars (+60%) | revert |
  | 2026-11-13 | Answer in the question’s language (prompt fix) | Stops language flips | row 06 answered in German (k=8 run) | row 06 in English; key facts unchanged	 | keep |

## Phase 5 cost-study measurements

Measurements below are copied from the saved runs in `eval/results/cost-*.json`.
Quality is marked `not rated` because the judge was disabled and no human ratings are recorded.

| change | calls | tokens (input/output) | cost (USD) | latency (ms) | quality |
|---|---:|---:|---:|---:|---|
| baseline | 129 | 26,521 / 8,394 | 0.0289413 | 545,548.61 | not rated |
| group size 8 → 16 | 119 | 24,746 / 7,174 | 0.0253588 | 402,961.4 | not rated |
| summarize chunk size 500 → 800 | 73 | 20,888 / 5,176 | 0.0192064 | 198,922.75 | not rated |
| skip chunks shorter than 450 chars | 127 | 26,587 / 9,268 | 0.0311461 | 495,650.48 | not rated |
| sample ratio 1.0 → 0.5 | 63 | 12,994 / 4,103 | 0.0141557 | 141,800.1 | not rated |


baseline: cov 4 / acc 4 / read 4 (mega-ampere error; LaTeX)
group size 8 → 16: cov 4 / acc 4 / read 4 (mega-ampere error)
summarize chunk size 500 → 800: cov 3 / acc 3 / read 3 (mega-ampere, attosecond, wrong quadrupole type; leaked instruction text)
skip chunks shorter than 450 chars: cov 4 / acc 3 / read 2 (mega-ampere, attosecond, "exact" match; unrequested German section; bibliography noise)
sample ratio 1.0 → 0.5: cov 3 / acc 5 / read 4 (no errors, but omits 650 nm, 13 cm and the four-orders claim)


| group size 16, new prompts (v2) | 118 | 36,570 / 9,133 | 0.0338 | 329,261 | cov 4 / acc 2 / read 3 (mega-ampere/attosecond claimed as achieved; chicane "acted as spectrometer"; invented "could be used" paragraph; too long) |
| group size 16, new prompts, skip references | 93 | 28,625 / 7,810 | 0.0281 | 305,341 | cov 4 / acc 5 / read 4 (no errors found; misses four-orders claim, 0.29 MeV/µm, CPA analogy) |

## LLM comparison (T5.8)

Copy the numbers from `docs/llm-comparison.md`, generated from real runs (see the README). Replace
the placeholder row; use one row per model.

| Date | Provider / model | Questions | Intent accuracy | Key facts: answer | Median latency (ms) | LLM calls | Tokens (input/output) | Cost, LLM only (USD) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| _YYYY-MM-DD_ | _provider / model_ | _QA and analysis, or summary_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
