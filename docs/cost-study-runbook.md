# Cost-study runbook (human-run experiments)

These commands are for the human to run, one document and one change at a time. No new experiments
are run by this documentation update; historical measurements are recorded in
[docs/experiments.md](experiments.md). Use the existing physics-paper PDF and the one-row summary
dataset. The PowerShell commands copy the PDF into a temporary directory so the evaluation runner
sees exactly one document.

Current defaults are group size 16 and skip references enabled. The historical experiment rows used
the old defaults (group size 8 and skip references disabled) unless a command explicitly overrides
them; the follow-up run with `--summarize-skip-references` used the new reference-skipping behavior.
These results are retained as recorded and were not rerun when the defaults changed.

## Setup and call-count formula

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:DOC_AGENT_RUN_REAL = "0"
$env:DOC_AGENT_LLM_PROVIDER = "gemini"
$env:DOC_AGENT_LLM_MODEL = "gemini-3.5-flash-lite"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_EMBEDDING_MODEL = ""
$env:DOC_AGENT_VECTOR_STORE = "memory"
$env:DOC_AGENT_CHUNK_SIZE = "500"
$env:DOC_AGENT_CHUNK_OVERLAP = "50"
$StudyDocs = Join-Path $env:TEMP "doc-agent-cost-study-docs"
New-Item -ItemType Directory -Force $StudyDocs | Out-Null
Copy-Item eval\docs\2611.13436v1.pdf (Join-Path $StudyDocs "2611.13436v1.pdf") -Force
$Paper = Join-Path $StudyDocs "2611.13436v1.pdf"
$N500 = [int](python -c "from pathlib import Path; from doc_agent.services.ingestion import load_file_chunks; print(len(load_file_chunks(Path(r'$Paper'), 500, 50)))")
$N800 = [int](python -c "from pathlib import Path; from doc_agent.services.ingestion import load_file_chunks; print(len(load_file_chunks(Path(r'$Paper'), 800, 50)))")
$Eligible450 = [int](python -c "from pathlib import Path; from doc_agent.services.ingestion import load_file_chunks; print(sum(len(c.strip()) >= 450 for c in load_file_chunks(Path(r'$Paper'), 500, 50)))")
```

With the checked-in PDF and current text extraction, `$N500` is 97, `$N800` is 58, and
`$Eligible450` is 96. Recompute these values if the PDF, parser, or chunk overlap changes.

For `n` selected chunks and group size `g`, the summarizer makes `n` map calls, then repeatedly
merges groups:

```text
reduce(n, g):
    total = 0
    while n > 1:
        groups = ceil(n / g)
        total += groups - 1 if n mod g = 1 else groups
        n = groups
    return total

expected LLM calls for one first-turn summary = 1 router call + n map calls + reduce(n, g)
```

Groups containing one summary are carried forward without an LLM call.
The formula excludes retries; retries are recorded as additional actual calls. A first-turn summary
does not call the follow-up rewriter. With `n=97`, `g=8`: reductions are `ceil(97/8)=13`,
with one singleton carried (12 reduce calls), then `ceil(13/8)=2` and `ceil(2/8)=1`; total calls
are `1 + 97 + 12 + 2 + 1 = 113`.

The Gemini free tier may limit usage to about **15 requests per minute**. Summaries can exceed
that rate, especially with concurrent workers. Keep workers fixed at 2 for these comparisons and
pause at least 65 seconds between runs to let the rate-limit window clear. Retries may extend a run.

## Baseline, then one variable at a time

Each command overrides the same baseline settings except for the one named change. Prices remain
TBD until you fill `docs/pricing.json`; in that state the runner reports a null cost and a warning.

### Baseline

Expected: `1 + 97 + 12 + 2 + 1 = 113` LLM calls (before retries).

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 8 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 1.0 --out eval\results\cost-baseline.json
```

Add a row to `docs/experiments.md` with `change=baseline` and the measured calls, tokens, cost,
latency, and quality. Then pause:

```powershell
Start-Sleep -Seconds 65
```

### Change 1: reduce summaries merged per call's breadth (group size 8 → 16)

Only group size changes. Expected: seven groups with one singleton carried (6 reduce calls), then
one final merge; `1 + 97 + 6 + 1 = 105` calls.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 16 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 1.0 --out eval\results\cost-group16.json
Start-Sleep -Seconds 65
```

### Change 2: summarization chunk size (500 → 800 characters)

Only the summarization chunk size changes. `$N800` is 58. Expected: reductions `8 + 1`, so
`1 + 58 + 8 + 1 = 68` calls.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 8 --summarize-chunk-size 800 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 1.0 --out eval\results\cost-chunk800.json
Start-Sleep -Seconds 65
```

### Change 3: skip short chunks (minimum 450 characters)

Only the minimum-content threshold changes. `$Eligible450` is 96. Expected: reductions `12 + 2 + 1`,
so `1 + 96 + 12 + 2 + 1 = 112` calls.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 8 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 450 --summarize-sample-ratio 1.0 --out eval\results\cost-min450.json
Start-Sleep -Seconds 65
```

### Change 4: sample half of the eligible chunks

Only sample ratio changes. The deterministic sample contains `ceil(97 × 0.5) = 49` chunks.
Expected: seven groups with one singleton carried (6 reduce calls), then one final merge, so
`1 + 49 + 6 + 1 = 57` calls.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 8 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 0.5 --out eval\results\cost-sample50.json
```

## Follow-up runs after the summary-quality fixes

These two runs use the improved prompts and output clean-up (branch `phase-5/summary-quality`),
so compare them with each other and with a fresh baseline, not with the older result files.
Run them after the earlier changes, again pausing 65 seconds between runs.

With `--summarize-skip-references`, the `k` chunks that belong to the trailing bibliography and back
matter are dropped before summarizing. Count them once (no LLM calls) and put the number in `$Skipped`:

```powershell
$Skipped = [int](python -c "from pathlib import Path; from doc_agent.services.ingestion import load_file_chunks; from doc_agent.services.base import Chunk; from doc_agent.nodes._backmatter import drop_back_matter; t = load_file_chunks(Path(r'$Paper'), 500, 50); print(drop_back_matter([Chunk(x, 'p', i) for i, x in enumerate(t)])[1])")
```

The summarizer then sees `n = N - k` chunks (`k = $Skipped`, `N = $N500` = 97 here), and:

```text
expected LLM calls = 1 router + (N - k) map calls + reduce(N - k, g)
```

The runner prints `Skipped back-matter chunks: k` and stores it as `counts.skipped_chunks` (and
`usage.skipped_chunks`) in the result file; its `llm_calls_expected` already uses `N - k`.

### Follow-up 1: group size 16 (new prompts, references kept)

Same as change 1. Expected: `1 + 97 + 6 + 1 = 105` calls.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 16 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 1.0 --out eval\results\cost-group16-v2.json
Start-Sleep -Seconds 65
```

### Follow-up 2: group size 16 plus skipping references

Same as follow-up 1 plus `--summarize-skip-references`. Expected: `1 + (97 - k) + reduce(97 - k, 16)`
calls; with the checked-in PDF `$Skipped` is 21, so `n = 76`, reductions `5 + 1`, and
`1 + 76 + 5 + 1 = 83` calls. Use your measured `$Skipped` if it differs.

```powershell
python -m doc_agent.eval --dataset eval\cost-study-dataset.jsonl --docs $StudyDocs --include-summarize --limit 1 --chunk-overlap 50 --summarize-group-size 16 --summarize-chunk-size 500 --summarize-workers 2 --min-chunk-chars 0 --summarize-sample-ratio 1.0 --summarize-skip-references --out eval\results\cost-group16-noref.json
```

Check that `counts.llm_calls_actual` matches `counts.llm_calls_expected` (before retries), and
rate both summaries with the sheet below, looking in particular for outlook sentences reported as
results, leaked instructions, translations and leftover LaTeX.

## Experiment log and summary-quality ratings

For each run, add exactly one measured row to `docs/experiments.md`. Keep calls/tokens/cost/latency
from the result JSON; keep cost as `null` while prices are TBD. Rate each summary from 1 (poor) to
5 (excellent), using the same source document and the same rating standard for every run.

| change | calls | tokens (input/output) | cost (USD) | latency (ms) | quality |
|---|---:|---:|---:|---:|---|
| baseline |  |  |  |  |  |
| group size 8 → 16 |  |  |  |  |  |
| summarize chunk size 500 → 800 |  |  |  |  |  |
| skip chunks shorter than 450 chars |  |  |  |  |  |
| sample ratio 1.0 → 0.5 |  |  |  |  |  |
| group size 16, new prompts (v2) |  |  |  |  |  |
| group size 16, new prompts, skip references |  |  |  |  |  |

Use this rating sheet for every saved summary:

| Run | Coverage (1–5) | Accuracy (1–5) | Readability (1–5) | Notes |
|---|---:|---:|---:|---|
| baseline |  |  |  |  |
| group size 8 → 16 |  |  |  |  |
| summarize chunk size 500 → 800 |  |  |  |  |
| skip chunks shorter than 450 chars |  |  |  |  |
| sample ratio 1.0 → 0.5 |  |  |  |  |
| group size 16, new prompts (v2) |  |  |  |  |
| group size 16, new prompts, skip references |  |  |  |  |
