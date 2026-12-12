# Report evidence (human-run)

This is preparation only: the screenshots and traced run still need to be made by the human.
LangSmith uploads prompts and document text to a third party. Use **only** the public arXiv
paper `eval\docs\2611.13436v1.pdf`, not private documents or existing private conversations.
Confirm the reference answers in [the evaluation notes](../eval/README.md) against the paper.
The PDF is not tracked; supply it in `eval\docs` if it is missing.

## Short traced evaluation

Run from the repository root in an activated PowerShell terminal. This uses the existing
`--limit` option and [three existing questions](../eval/dataset_trace.jsonl): QA, analysis, and
summarize. The runner ingests *every supported file* in `--docs`, so copying only the PDF to a
new temporary directory and using an in-memory store prevents other documents or existing vectors
from entering the trace. Gemini credentials and an available model are needed as in the
[README](../README.md); real calls consume quota or money.

Set the three LangSmith variables only in this terminal, never in `.env`, source, screenshots,
or a commit. Before starting, make sure `.env` does not enable LangSmith tracing or contain a
LangSmith key; environment removal alone would otherwise allow `.env` to re-enable tracing.
Do not paste a key into the command, chat, or a terminal recording. The following prompts
securely for it. The script clears the LangSmith variables even if the run fails.

```powershell
.\.venv\Scripts\Activate.ps1
$TraceRoot = Join-Path $env:TEMP ("doc-agent-trace-" + [guid]::NewGuid().ToString())
$TraceDocs = Join-Path $TraceRoot "docs"
New-Item -ItemType Directory -Path $TraceDocs -Force | Out-Null
Copy-Item -LiteralPath "eval\docs\2611.13436v1.pdf" -Destination $TraceDocs -ErrorAction Stop

$env:DOC_AGENT_LLM_PROVIDER = "gemini"
$env:DOC_AGENT_LLM_MODEL = "gemini-3.5-flash-lite"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_VECTOR_STORE = "memory"
$env:LANGSMITH_PROJECT = Read-Host "LangSmith project name"
$Secret = Read-Host "LangSmith API key" -AsSecureString
try {
    $env:LANGSMITH_API_KEY = [System.Net.NetworkCredential]::new("", $Secret).Password
    $env:LANGSMITH_TRACING = "true"
    python -m doc_agent.eval --dataset eval\dataset_trace.jsonl --docs $TraceDocs --limit 3 --include-summarize --k 4 --chunk-size 500 --chunk-overlap 50 --summarize-chunk-size 800 --summarize-sample-ratio 0.1 --summarize-group-size 16 --summarize-workers 2 --summarize-skip-references --out (Join-Path $TraceRoot "trace-evidence.json")
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed; inspect the error before retrying." }
} finally {
    Remove-Item Env:\LANGSMITH_TRACING, Env:\LANGSMITH_API_KEY, Env:\LANGSMITH_PROJECT -ErrorAction SilentlyContinue
    Remove-Variable Secret -ErrorAction SilentlyContinue
}
```

The runner prints the estimated calls before graph execution and actual calls afterward; retries
can increase them. Routing is model-dependent, so check the actual intent for each question.
The summary samples only 10% of eligible chunks, so it can omit important material. The memory
store uses word-overlap retrieval, not the final run's Chroma configuration. This short run is
for screenshots, **not** a substitute for the full final evaluation or its quality/cost results.
`--include-summarize` is essential; without it the summary row is skipped. `--judge` is not used.
The local JSON, including answers and retrieved text, remains at
`$TraceRoot\trace-evidence.json`; review it before sharing and do not overwrite `final.json`.
When finished, close the terminal or clear the `DOC_AGENT_*` overrides as well.

## Screenshot and figure checklist

Save only after cropping or hiding **API keys, email addresses, and workspace identifiers**.
Check the entire image, including URLs, sidebars and browser tabs. Do not invent missing token,
cost, latency, or citation values: label them unavailable when the provider or screen omits them.

| File under `docs/figures/` | What to show and how to reproduce |
|---|---|
| `langsmith-trace-qa.png` | In the selected LangSmith project, open the QA run for question 02; expand `rewrite`, `router`, `qa`, and the Gemini call. Show available node/run latency and input/output tokens, the English answer and `[n]` citations with source where visible. |
| `langsmith-trace-analysis.png` | Open question 14's analysis run; show `router` and `analysis`, available latency/tokens, and the English answer with citations. |
| `langsmith-trace-summarize.png` | Open question 01's summarize run; expand the graph and map/reduce model calls. Show available node latency and tokens and the English summary; note the 10% sample. Summaries do not provide QA-style source citations. |
| `langsmith-project-runs.png` | Open the project runs list/dashboard for the three questions. Show run names, latency and available token counts and estimated cost; identify missing cost as unavailable rather than zero. |
| `studio-graph.png` | Start Studio as below; show `rewrite`, `router`, and the `chat`, `qa`, `analysis`, and `summarize` branches. |
| `ui-qa.png` | Run the isolated UI below, upload the public PDF, ask question 02, and expand Sources. Show the English answer, `[n]` citations and PDF filename/chunk. |
| `ui-summary.png` | In the same isolated UI, ask question 01 and show the English summary. Record the sampling setting; do not imply the summary has citations. |
| `results-table.png` | Open [results.md](results.md) and capture the baseline/final table, including latency and `n/a` entries. The saved results, not the short trace, supply these numbers. |
| `architecture.png` | Render the first Mermaid diagram in [architecture.md](architecture.md); capture the interface, graph, and service layers. |
| `ingestion-pipeline.png` | Render the ingestion Mermaid diagram in [architecture.md](architecture.md); capture extraction, chunking, and storage paths. |
| `agent-graph.png` | Render [graph.mmd](graph.mmd), exported offline by `python scripts\export_graph.py`; show all four routes. |
| `fig-eval-baseline-vs-final.png` | Run `python scripts\make_figures.py` offline after installing the `figures` extra; compare rates from the saved baseline and final JSON, with unavailable rates marked `n/a`. |
| `fig-latency-per-node.png` | The same command plots recorded per-node **means** in milliseconds, not medians. |
| `fig-cost-study.png` | The same command plots actual calls and estimated LLM-only costs; consult [experiments.md](experiments.md) for tokens, quality ratings and experiment context. |
| `fig-llm-comparison.png` | Run `python scripts\make_llm_comparison_figure.py` offline (same `figures` extra); it plots cost, calls, tokens and key facts from the four `eval\results\llm-*.json` files and omits latency (free tier vs paid account). Inputs and command: [fig-llm-comparison-sources.md](figures/fig-llm-comparison-sources.md). |
| `language-pinning.png` | Show the recorded language-drift comparison in [experiments.md](experiments.md), or compare the saved before/after answers listed below; identify the language in each. |
| `sprint-timeline.png` | If the supervisor requests it, build a timeline from the dated [sprint notes](sprints/) and label missing dates or unrecorded ceremonies instead of inventing a burndown. |

The exact figure inputs and regeneration command are recorded in
[figures-sources.md](figures/figures-sources.md). Review placement and captions manually.

## Studio and UI

Studio is already registered by [langgraph.json](../langgraph.json) and
[studio.py](../src/doc_agent/studio.py); no setup change is needed. It requires Python 3.11+
and the optional `studio` extra. In a separate terminal, use fake providers and turn tracing off
before starting; the configuration also reads `.env`, so keep LangSmith credentials out of it:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[studio]"
$env:LANGSMITH_TRACING = "false"
$env:DOC_AGENT_LLM_PROVIDER = "fake"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_VECTOR_STORE = "memory"
langgraph dev
```

Open the Studio URL printed by the server, sign in if prompted, select `doc_agent`, and capture
the graph. Stop the server with Ctrl+C. Do not submit private documents or conversations.
The graph uses the dev server's persistence rather than the application's SQLite checkpointer.

For UI figures, start a separate UI process with an isolated checkpoint location and in-memory
store. With tracing off and the Gemini key already configured locally, run:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[ui]"
$env:LANGSMITH_TRACING = "false"
$env:DOC_AGENT_MODE = "embedded"
$env:DOC_AGENT_LLM_PROVIDER = "gemini"
$env:DOC_AGENT_LLM_MODEL = "gemini-3.5-flash-lite"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_VECTOR_STORE = "memory"
$env:DOC_AGENT_SUMMARIZE_CHUNK_SIZE = "800"
$env:DOC_AGENT_SUMMARIZE_SAMPLE_RATIO = "0.1"
$env:DOC_AGENT_PERSIST_DIR = Join-Path $env:TEMP ("doc-agent-ui-" + [guid]::NewGuid().ToString())
$env:DOC_AGENT_CHECKPOINT_DB = Join-Path $env:DOC_AGENT_PERSIST_DIR "checkpoints.sqlite"
streamlit run src\doc_agent\ui\app.py
```

Upload only the public PDF, use a new conversation, and follow the
[demo checklist](demo.md). UI questions make real model calls; summaries can still take time.
Stop with Ctrl+C and close the terminal or clear the overrides. The isolated UI checkpoint
directory remains in the temporary directory until the human removes it.

## Report source map

| Report section / figure | Supporting repository file |
|---|---|
| Architecture and ingestion | [architecture.md](architecture.md) |
| Agent graph and Studio | [graph.mmd](graph.mmd), [ADR-0011](adr/0011-langsmith-tracing-and-studio.md), [langgraph.json](../langgraph.json) |
| Baseline/final results and latency | [results.md](results.md), [baseline.json](../eval/results/baseline.json), [final.json](../eval/results/final.json) |
| Cost study and quality | [experiments.md](experiments.md), [cost-study runbook](cost-study-runbook.md), [pricing.md](pricing.md) |
| Evaluation and LLM comparison | [evaluation.md](evaluation.md), [llm-comparison.md](llm-comparison.md), [ADR-0020](adr/0020-llm-comparison-method.md) |
| Configuration and hosted demo | [configuration.md](configuration.md), [hosting.md](hosting.md), [ADR-0021](adr/0021-read-only-public-demo.md) |
| Language pinning and recorded comparison | [experiments.md](experiments.md), [final-run1-language-drift.json](../eval/results/final-run1-language-drift.json), [after-language-fix.json](../eval/results/after-language-fix.json), [language tests](../tests/test_language_pin.py) |
| Scrum process | [sprint notes](sprints/), [ADR index](adr/README.md), [Scrum adaptation ADR](adr/0003-scrum-adaptation.md), repository pull-request history |

## Evidence of Scrum

- [ ] Use [sprint notes](sprints/) for plans, completed work and reviews; each note's
  Retrospective section holds retrospective evidence. Fill gaps honestly with the human.
- [ ] Use the [ADR index](adr/README.md) and [Scrum adaptation decision](adr/0003-scrum-adaptation.md)
  for recorded decisions.
- [ ] The human can use the repository's GitHub **Pull requests** page for PR discussions,
  reviews and merge history; PRs are not stored as local sprint notes. Capture only public,
  redacted material.
