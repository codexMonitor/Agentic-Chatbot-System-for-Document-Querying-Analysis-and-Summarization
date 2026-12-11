# Agentic Chatbot System for Document Querying, Analysis, and Summarization

`doc_agent` is a document assistant for querying, analysis, and summarization. It ingests
documents, retrieves relevant passages and can return citations; its LangGraph workflow rewrites
follow-up questions, routes them, and runs the chat, QA, analysis, or summarize node.

## Requirements

- Windows with PowerShell, Git, and Python 3.10 or newer (3.11+ for the optional Studio tools).
- A Gemini API key for real Gemini chat and embeddings. The initial offline configuration needs no
  key; Anthropic, Supabase, and LangSmith credentials are optional.

## Setup

In PowerShell:

```powershell
git clone https://github.com/codexMonitor/Agentic-Chatbot-System-for-Document-Querying-Analysis-and-Summarization.git
cd Agentic-Chatbot-System-for-Document-Querying-Analysis-and-Summarization
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

`.env` is local and **never committed**. Never put real keys in documentation or tests. Environment
variables already set in PowerShell override `.env`. The example starts with fake chat and
embeddings and an in-memory store, so the CLI and tests work offline without a key. The UI needs
the additional `ui` extra, installed below.

For the recommended Gemini and persistent Chroma configuration, edit `.env` and set
`GEMINI_API_KEY` to your own key, then change:

```dotenv
DOC_AGENT_LLM_PROVIDER=gemini
DOC_AGENT_LLM_MODEL=gemini-3.5-flash-lite
DOC_AGENT_EMBEDDING_PROVIDER=gemini
DOC_AGENT_EMBEDDING_MODEL=gemini-embedding-001
DOC_AGENT_VECTOR_STORE=chroma
```

Verify model availability in your provider account. `ANTHROPIC_API_KEY` is optional for Claude;
`SUPABASE_URL` and `SUPABASE_API_KEY` are required only for Supabase; `LANGSMITH_TRACING`,
`LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` are optional for tracing. Use your own values, not the
example placeholders. Enabling LangSmith tracing sends prompts and document text to its cloud;
use public or sample documents and review provider data policies before uploading sensitive files.

## Run

From the activated environment, run the embedded browser UI:

```powershell
pip install -e ".[ui]"
streamlit run src\doc_agent\ui\app.py
```

Upload documents and ask questions in the browser. The sidebar offers configured chat providers,
with Gemini first when available. Anthropic requires `ANTHROPIC_API_KEY`; verify the default
`DOC_AGENT_ANTHROPIC_MODEL` in the Anthropic Console or set it to an available model. The chat
provider can be changed without changing embeddings or re-indexing.

Alternatively, run the CLI:

```powershell
python -m doc_agent data\sample.txt
doc-agent --thread my-conversation data\sample.txt
```

Ask a question at `you>` and enter `quit` to exit. Reuse a thread ID to resume its SQLite-backed
history. Supported files are PDF, DOCX, TXT, MD, Excel `.xlsx`, and CSV. Scanned PDFs require OCR,
which is not provided. Excel formulas use cached values; legacy `.xls` and macro-enabled workbooks
are not supported.

For a separate HTTP API and UI, set `DOC_AGENT_MODE=http`, start
`uvicorn doc_agent.api.main:app --reload` in one activated terminal, and run the Streamlit command
above in another. `DOC_AGENT_API_URL` selects the API endpoint. See the [demo](docs/demo.md).

### Configuration

The complete settings and placeholder values are in [.env.example](.env.example). In particular:

| Variables | Purpose |
|---|---|
| `DOC_AGENT_LLM_PROVIDER`, `DOC_AGENT_LLM_MODEL`, `GEMINI_API_KEY` | Select Gemini chat and its model and key, or use `fake` offline. |
| `DOC_AGENT_ANTHROPIC_MODEL`, `ANTHROPIC_API_KEY` | Configure optional Anthropic chat. |
| `DOC_AGENT_EMBEDDING_PROVIDER`, `DOC_AGENT_EMBEDDING_MODEL` | Select Gemini embeddings or the offline `fake` embedder. |
| `DOC_AGENT_VECTOR_STORE`, `DOC_AGENT_PERSIST_DIR` | Select `memory`, `chroma`, or `supabase`; Chroma stores local data in the persistence directory. |
| `SUPABASE_URL`, `SUPABASE_API_KEY` | Supabase project URL and server-side secret key when using Supabase. |
| `DOC_AGENT_LLM_MAX_RETRIES`, `DOC_AGENT_SUMMARIZE_WORKERS` | Control provider retries and summary concurrency. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional tracing; off by default. |

For Supabase, execute the entire [SQL setup](docs/supabase.sql), then set
`DOC_AGENT_VECTOR_STORE=supabase`, `SUPABASE_URL`, and the server-side secret `SUPABASE_API_KEY`.
Never expose that key to the browser. The SQL uses 3072-dimensional vectors matching
`gemini-embedding-001`; see [ADR-0013](docs/adr/0013-supabase-pgvector.md) for security and
re-indexing details. The application has no multi-user authentication or isolation.
Changing the embedding provider or model requires re-ingesting into a compatible store; do not
mix existing vectors with the new model.

## Tests

With the `dev` extra installed, run:

```powershell
ruff check .
pytest -q
pre-commit run --all-files
```

Tests marked `real` are skipped unless `DOC_AGENT_RUN_REAL=1`. Enabling them calls real providers
and can consume money or quota; configured provider credentials and services are required. Leave
the variable unset or set it to `0` for offline tests. Tests disable LangSmith tracing. No pytest
test is skipped because the evaluation PDF is missing. In a fresh dev-only install,
`tests\test_ui.py::test_embedded_ui_starts_with_fake_services` is also skipped if
`streamlit.testing.v1` is unavailable.

## Evaluation

The recorded final run uses the following command and the real Gemini/Chroma settings described in
[results](docs/results.md). It makes real provider calls, consuming quota or money. Download PDF
version v1 of [arXiv 2611.13436](https://arxiv.org/abs/2611.13436) and save it as
`eval\docs\2611.13436v1.pdf`. This third-party PDF is intentionally untracked and `eval\docs` is
git-ignored; the workbook `eval\docs\sample_financial_report.xlsx` is tracked. The required `--docs`
argument has no default. The runner ingests all supported files in the specified directory,
including the workbook. If the PDF is missing, the runner does not check for it and continues, so
the results do not evaluate the intended paper. It errors if the directory does not exist or has
no supported documents. Summaries are skipped by default. Review the reference answers as described
in [the evaluation notes](eval/README.md).

```powershell
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --out eval\results\final.json
python scripts\make_results.py
```

The first command overwrites the saved final results; the second regenerates
[docs/results.md](docs/results.md) from the saved baseline and final JSON files. See that report
for the full reproduction settings and metric caveats. Optional `--judge` evaluation requires
`pip install -e ".[eval]"` and additional real Gemini calls.

For offline report charts, install `pip install -e ".[figures]"` and run
`python scripts\make_figures.py`. The figures and their input provenance are written to
`docs\figures`; missing baseline metrics remain unavailable.

## Running the LLM comparison

Compare chat models on the same questions and documents. These commands make real provider calls.
`--provider` and `--model` change only the chat LLM, so the embedding settings stay the same for
every run. Set `GEMINI_API_KEY` and `ANTHROPIC_API_KEY` first; a provider without a key is rejected
before any call is made.

Use a separate, empty store so that documents uploaded in the UI are not retrieved, and run both
models on the same commit with no uncommitted changes:

```powershell
$env:DOC_AGENT_EMBEDDING_PROVIDER = "gemini"
$env:DOC_AGENT_EMBEDDING_MODEL = "gemini-embedding-001"
$env:DOC_AGENT_VECTOR_STORE = "chroma"
$env:DOC_AGENT_PERSIST_DIR = ".doc_agent_data\llm-comparison"
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --provider gemini --model gemini-3.5-flash-lite --out eval\results\llm-gemini.json
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --provider anthropic --model claude-haiku-5-5 --out eval\results\llm-claude.json
python scripts\compare_llms.py eval\results\llm-gemini.json eval\results\llm-claude.json
```

The last command is offline and writes `docs\llm-comparison.md`. It refuses runs whose dataset,
documents, chunk size, `k`, embedding model or commit differ, unless `--allow-mismatch` is given.

- Without `--out`, each run is saved as `eval\results\<UTC-timestamp>-<provider>-<model>.json`.
- `--ids 02,14` runs only those questions. Summaries still need `--include-summarize`.
- `--summary <file> <file>` adds a section comparing summarization runs.

Costs in the report are estimates for the chat LLM only. Claude's output tokens include its
thinking; Gemini's thinking tokens are counted separately, so the report shows a second cost that
adds them where Gemini reports them. See
[ADR-0020](docs/adr/0020-llm-comparison-method.md) for the method and its limits.

## Cost and limits

Real provider usage costs money or quota. Free-tier rate limits can cause long waits: transient
errors and rate limits are retried, while authentication errors are not. Follow-up rewriting adds
an LLM call after the first turn, and long summaries can require many calls. See
[pricing](docs/pricing.md) and [experiments](docs/experiments.md); costs are estimates, not invoices.

## Known limitations

- Router labels can be ambiguous, so intent accuracy is not a definitive measure of answer quality.
- The recorded evaluations and summary experiments are single runs, not statistically conclusive.
- Summaries can omit facts or include unfaithful details; check important claims against the source.
- Free-tier rate limits and retries can cause large latency outliers.
- Embedding token usage and total embedding cost were not measured in the final evaluation.
- Table chunks are text: arithmetic can be wrong and retrieval can miss rows needed for a calculation.

## Project layout

```text
src\doc_agent\  Graph, nodes, services, CLI, API, UI, and evaluation runner
tests\          Offline tests and opt-in real-provider tests
docs\           Architecture, decisions, results, and experiment notes
eval\           Datasets, sample documents, and saved results
scripts\        Graph export and results generation
```

See the [architecture](docs/architecture.md), generated [graph](docs/graph.mmd), and
[ADR index](docs/adr/README.md).

See the [report evidence guide](docs/report-evidence.md) for human-run traces and figures.

## Extension recipes

- Add a capability with a node factory, graph node and router-map entry, and router prompt update.
- Add an LLM adapter and registry entry, its SDK dependency, and a placeholder key in `.env.example`;
  use the existing retry and error helpers. Nodes must not import provider implementations.
- Add an embedder or vector-store implementation through the existing service interfaces and
  registries; re-ingest when changing embeddings.
- Add document loaders to the shared ingestion service so CLI, API, and UI use the same behavior.
