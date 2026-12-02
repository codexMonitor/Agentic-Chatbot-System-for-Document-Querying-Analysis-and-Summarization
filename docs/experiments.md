  | Date | Change | Hypothesis | Metrics before | Metrics after | Decision |
  |---|---|---|---|---|---|
  | 2026-11-13 | k: 4 → 8 | More context improves answers | key facts: answer 0.936, context 0.962; 4.9 chunks | same scores; 9.7 chunks (about 2x context) | revert |
  | 2026-11-13 | chunk size: 500 → 800 | Bigger chunks keep facts together | key facts: answer 0.936; about 2,400 context chars | answer 0.962 (+1 fact, within noise); about 3,900 chars (+60%) | revert |
  | 2026-11-13 | Answer in the question’s language (prompt fix) | Stops language flips | row 06 answered in German (k=8 run) | row 06 in English; key facts unchanged	 | keep |

## Phase 5 cost-study measurements

Add measured results only after running the human-only steps in [the cost-study runbook](cost-study-runbook.md).
The template is intentionally blank; no real cost-study experiments have been run.

| change | calls | tokens (input/output) | cost (USD) | latency (ms) | quality |
|---|---:|---:|---:|---:|---|
| baseline |  |  |  |  |  |
| group size 8 → 16 |  |  |  |  |  |
| summarize chunk size 500 → 800 |  |  |  |  |  |
| skip chunks shorter than 450 chars |  |  |  |  |  |
| sample ratio 1.0 → 0.5 |  |  |  |  |  |
