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

Numbers are copied from the result files in `eval/results/` and from
[llm-comparison.md](llm-comparison.md). Gemini is the reference, so its rows have no "before".
Both models ran on commit `52759d9` with the same documents and settings. No hypothesis was recorded
before the runs, so that column states the question being tested. Cost is an estimate for the chat
LLM only.

| Date | Change | Hypothesis | Metrics before (Gemini) | Metrics after | Decision |
|---|---|---|---|---|---|
| 2026-12-11 | QA and analysis (14 questions): gemini / `gemini-3.5-flash-lite` (`llm-gemini.json`) | Reference run | none (reference) | intent 0.857; key facts: answer 0.936, context 0.962; invalid citations 0.000; median latency 1,705 ms; 29 calls; tokens 16,517 / 2,326; $0.010770 | reference |
| 2026-12-11 | QA and analysis (14 questions): anthropic / `claude-haiku-5-5` (`llm-claude.json`) | Does Claude match Gemini on quality and cost? | intent 0.857; key facts: answer 0.936, context 0.962; invalid citations 0.000; median latency 1,705 ms; 29 calls; tokens 16,517 / 2,326; $0.010770 | intent 0.857; key facts: answer 0.962 (+1 fact, within noise), context 0.962; invalid citations 0.000; median latency 3,221 ms; 28 calls; tokens 23,114 / 9,812 (4,200 thinking); $0.007217 | no default changed; Claude stays selectable |
| 2026-12-11 | Summary (1 question): gemini / `gemini-3.5-flash-lite` (`llm-summary-gemini.json`) | Reference run | none (reference) | 92 calls (9 retries); tokens 29,534 / 8,587; latency 303,080 ms; 0 failed chunks; $0.030328; quality not rated | reference |
| 2026-12-11 | Summary (1 question): anthropic / `claude-haiku-5-5` (`llm-summary-claude.json`) | Does Claude match Gemini on cost and calls? | 92 calls (9 retries); tokens 29,534 / 8,587; latency 303,080 ms; 0 failed chunks; $0.030328; quality not rated | 83 calls (0 retries); tokens 48,491 / 39,313 (21,703 thinking); latency 114,624 ms; 0 failed chunks; $0.024506; quality not rated | no default changed; rate both summaries first |

These are single runs, and the latencies are not comparable. See the caveats in
[ADR-0020](adr/0020-llm-comparison-method.md#result).
