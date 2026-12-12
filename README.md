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
| `DOC_AGENT_ANTHROPIC_MODEL`, `ANTHROPIC_API_KEY` | Configure optional Anthropic chat. With `DOC_AGENT_LLM_PROVIDER=anthropic`, a Claude name in `DOC_AGENT_LLM_MODEL` also works if `DOC_AGENT_ANTHROPIC_MODEL` is not set. |
| `DOC_AGENT_EMBEDDING_PROVIDER`, `DOC_AGENT_EMBEDDING_MODEL` | Select Gemini embeddings or the offline `fake` embedder. |
| `DOC_AGENT_VECTOR_STORE`, `DOC_AGENT_PERSIST_DIR` | Select `memory`, `chroma`, or `supabase`; Chroma stores local data in the persistence directory. |
| `SUPABASE_URL`, `SUPABASE_API_KEY` | Supabase project URL and server-side secret key when using Supabase. |
| `DOC_AGENT_LLM_MAX_RETRIES`, `DOC_AGENT_SUMMARIZE_WORKERS` | Control provider retries and summary concurrency. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional tracing; off by default. |
| `DOC_AGENT_DEMO_MODE` | Public demo, read-only unless uploads are allowed; off by default. See [Hosting](#hosting). |
| `DOC_AGENT_MAX_REQUESTS_PER_SESSION`, `DOC_AGENT_MAX_REQUESTS_PER_DAY`, `DOC_AGENT_MAX_SUMMARIES_PER_DAY`, `DOC_AGENT_MAX_CONCURRENT_REQUESTS`, `DOC_AGENT_MAX_QUESTION_CHARS` | Demo usage limits: 30, 300, 5, 2 and 1000. No effect outside demo mode. |
| `DOC_AGENT_DEMO_ALLOW_UPLOADS` | Lets demo visitors who enter the password upload documents; off by default, and ignored without `DOC_AGENT_APP_PASSWORD`. |
| `DOC_AGENT_DEMO_MAX_UPLOAD_MB`, `DOC_AGENT_DEMO_MAX_UPLOADED_DOCUMENTS` | Demo upload limits: 5 MB per file and 5 uploaded documents. |
| `DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH` | Lets demo visitors who enter the password choose the model; off by default, and ignored without `DOC_AGENT_APP_PASSWORD`. |
| `DOC_AGENT_GEMINI_MODEL` | Gemini model offered next to Claude when `DOC_AGENT_LLM_MODEL` holds a Claude name: `gemini-3.5-flash-lite`. |
| `DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS` | Time allowed for one demo upload, including waits for rate limits: 240 seconds. |
| `DOC_AGENT_DEMO_SEED_DOCUMENTS` | Pre-loaded demo documents that visitors cannot replace or delete, separated by semicolons. Absent: `2611.13436v1.pdf` is protected. Empty: nothing is protected. |
| `DOC_AGENT_DEMO_BANNER_TEXT` | Rewords the one-line notice shown to demo visitors; empty uses the default. |
| `DOC_AGENT_APP_PASSWORD` | Optional UI password; empty leaves the UI open. |

For Supabase, execute the entire [SQL setup](docs/supabase.sql), then set
`DOC_AGENT_VECTOR_STORE=supabase`, `SUPABASE_URL`, and the server-side secret `SUPABASE_API_KEY`.
Never expose that key to the browser. The SQL uses 3072-dimensional vectors matching
`gemini-embedding-001`; see [ADR-0013](docs/adr/0013-supabase-pgvector.md) for security and
re-indexing details. The application has no user accounts. Outside demo mode, everyone who can open it
shares the same documents and conversations.
Changing the embedding provider or model requires re-ingesting into a compatible store; do not
mix existing vectors with the new model.

## Hosting

This publishes a read-only demo on Streamlit Community Cloud: visitors ask about documents you loaded
beforehand. You can also [allow uploads](#optional-allow-uploads) behind a password. Claude writes the
answers and summaries; Gemini creates the embeddings. [ADR-0021](docs/adr/0021-read-only-public-demo.md) explains the design and its risks.

### Try it locally first

This uses fake providers, so it needs no keys. Run it in a **new** PowerShell window, in a folder
without a `.env` file so that your real settings are not loaded:

```powershell
$repo = "D:\GitHub\Agentic-Chatbot-System-for-Document-Querying-Analysis-and-Summarization"
$work = "$env:TEMP\doc-agent-demo"
New-Item -ItemType Directory -Force $work | Out-Null
Set-Location $work
Remove-Item Env:GEMINI_API_KEY, Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
$env:LANGSMITH_TRACING = "false"
$env:DOC_AGENT_LLM_PROVIDER = "fake"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_VECTOR_STORE = "chroma"
$env:DOC_AGENT_PERSIST_DIR = "$work\data"
$env:DOC_AGENT_MAX_REQUESTS_PER_SESSION = "5"
$env:DOC_AGENT_MAX_SUMMARIES_PER_DAY = "1"
& "$repo\.venv\Scripts\python.exe" "$repo\scripts\seed_demo.py"
$env:DOC_AGENT_DEMO_MODE = "true"
& "$repo\.venv\Scripts\streamlit.exe" run "$repo\streamlit_app.py" --server.address localhost
```

The sidebar must show `fake / default` under Model. Ask for a summary twice to see the summary limit, and
a sixth question to see the session limit. Close the window afterwards to discard the settings.

### 1. Prepare the accounts

1. **Supabase:** create a new project used only for this demo. Its secret key gives full access, so
   never use a project that holds other data. In the SQL editor, run all of
   [docs/supabase.sql](docs/supabase.sql). Copy the project URL and a server-side secret key.
2. **Gemini:** create an API key used only for this demo. It is always needed, because it creates the
   embeddings for documents and questions. Set a spending limit or budget alert on
   every key that has billing enabled; a project without billing cannot be charged.
3. **Anthropic:** in the Claude Console, create an API key used only for this demo, preferably in its
   own workspace, and set a spend limit. Claude answers and summarizes, so visitors spend your credit.
   To use Gemini instead, skip this and follow [Change the model](#optional-change-the-model).

### 2. Load the documents from your computer

Run this in a new PowerShell window at the repository root, with the environment activated. It makes
real Gemini embedding calls. `Read-Host` keeps the keys out of the command history.

```powershell
$env:SUPABASE_URL = Read-Host "Demo Supabase URL"
$env:SUPABASE_API_KEY = Read-Host "Demo Supabase secret key"
$env:GEMINI_API_KEY = Read-Host "Demo Gemini key"
$env:DOC_AGENT_VECTOR_STORE = "supabase"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "gemini"
$env:DOC_AGENT_EMBEDDING_MODEL = "gemini-embedding-001"
$env:DOC_AGENT_DEMO_MODE = "false"
python scripts\seed_demo.py
```

By default this loads only `eval\docs\2611.13436v1.pdf`; pass other files or folders as arguments.
Load public documents only, because every visitor can read them. Check the list of documents it
prints at the end. Running it again replaces earlier copies. If you load other documents, list them
in `DOC_AGENT_DEMO_SEED_DOCUMENTS`; the script prints the line to use.

### 3. Create the app

You need admin permission on the GitHub repository, and the code must be pushed.

1. On [share.streamlit.io](https://share.streamlit.io), choose **Create app** and then the option for
   an app you already have.
2. Enter the repository, the branch `main`, and the file path `streamlit_app.py`.
3. Open **Advanced settings** and select Python **3.12**.
4. Copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) into **Secrets**, replace
   the placeholders, and keep `DOC_AGENT_DEMO_MODE = "true"`. Save and deploy.

The host installs [requirements.txt](requirements.txt), which omits packages that the demo does not
use, such as Chroma.

### 4. Check it

Go through the [public demo checklist](docs/demo.md#public-demo-checklist) on a phone before sharing
the link. An app from a public repository is public by default. To see that demo mode is on, check
that the question box says "Ask a question about the **sample** documents"; otherwise it says "your
documents".

### Optional: allow uploads

Visitors who enter the password can then upload documents, and delete uploaded ones. Everyone with
the password can read and delete every uploaded document. The pre-loaded paper stays protected unless
you change that in step 2.

1. Add these lines to the app's **Secrets**, keeping `DOC_AGENT_DEMO_MODE = "true"`:

   ```toml
   DOC_AGENT_APP_PASSWORD = "choose-a-long-password"
   DOC_AGENT_DEMO_ALLOW_UPLOADS = "true"
   ```

2. Choose which documents visitors cannot replace or delete, with `DOC_AGENT_DEMO_SEED_DOCUMENTS`:

   | In Secrets | Protected |
   |---|---|
   | No such line | `2611.13436v1.pdf` |
   | `DOC_AGENT_DEMO_SEED_DOCUMENTS = ""` | Nothing: every document can be replaced and deleted. |
   | `DOC_AGENT_DEMO_SEED_DOCUMENTS = "a.pdf;b.pdf"` | Only the documents listed. |

   Documents that are not protected count towards the limit of 5 uploaded documents.
   To check: a protected document has no delete button. Do not comment the line out to protect
   nothing: a line starting with `#` counts as no line.

   For a local run, use `"none.pdf"` instead of the empty value: in PowerShell,
   `$env:DOC_AGENT_DEMO_SEED_DOCUMENTS = ""` removes the variable.
3. Save and reboot the app from its menu on share.streamlit.io.

While the store holds no documents, the page asks visitors to upload one.

Each upload counts as one question towards the usage limits. A summary covers all documents, so
uploads make each summary use more LLM calls; consider lowering `DOC_AGENT_MAX_SUMMARIES_PER_DAY`.

To turn uploads off, set `DOC_AGENT_DEMO_ALLOW_UPLOADS = "false"` and reboot. Deleting the line is
not enough until the app restarts. Keep the password if you want the demo to stay private. Documents
already uploaded stay in Supabase and remain visible, so delete them in the app first.

### Optional: change the model

Unless you [allow a choice](#optional-let-visitors-choose-the-model), the sidebar only shows the model
set in **Secrets**. To change it, edit these lines, then save and reboot the app.

| Model | `DOC_AGENT_LLM_PROVIDER` | `DOC_AGENT_LLM_MODEL` | Key |
|---|---|---|---|
| Claude | `"anthropic"` | `"claude-haiku-5-5"` | `ANTHROPIC_API_KEY` |
| Gemini | `"gemini"` | `"gemini-3.5-flash-lite"` | `GEMINI_API_KEY` |

Leave the embedding settings and `GEMINI_API_KEY` in place either way; the documents do not need to be
loaded again. With Gemini, also set `DOC_AGENT_DEMO_BANNER_TEXT`, because the default notice names
Anthropic.

### Optional: let visitors choose the model

Visitors who enter the password then get the same selector as in local use. It offers Claude if
`ANTHROPIC_API_KEY` is set and Gemini if `GEMINI_API_KEY` is set, and starts on
`DOC_AGENT_LLM_PROVIDER`.

1. Set a spend limit on **both** keys (or keep the Gemini project without billing), because visitors
   can now spend on either. The usage limits count questions for both models together.
2. Add these lines to **Secrets**, then save and reboot the app. Without a password, the second line is
   ignored and the log says so.

   ```toml
   DOC_AGENT_APP_PASSWORD = "choose-a-long-password"
   DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH = "true"
   ```

With `DOC_AGENT_LLM_MODEL = "claude-haiku-5-5"`, Gemini uses `gemini-3.5-flash-lite`; set
`DOC_AGENT_GEMINI_MODEL` to use another. The default notice then names both services. To turn the
choice off, set `DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH = "false"` and reboot.

### Optional: trace with LangSmith

Use this only while you are the only user. **While tracing is on, questions, retrieved passages and
the text of uploaded documents are sent to LangSmith. API keys are the only thing masked.** The notice
on the page does not mention LangSmith, so turn tracing off again before you share the URL.

1. In **Secrets**, change the existing `LANGSMITH_TRACING` line and add the others below it:

   ```toml
   LANGSMITH_TRACING = "true"
   LANGSMITH_API_KEY = "your-langsmith-api-key-here"
   LANGSMITH_PROJECT = "doc-agent"
   ```

   Keep the quotes around `"true"`. Have only one `LANGSMITH_TRACING` line: a repeated name makes all
   the secrets unreadable. If your LangSmith account is in the EU region, also add
   `LANGSMITH_ENDPOINT = "https://eu.api.smith.langchain.com"`.
2. Save and reboot the app.

To turn it off, set `LANGSMITH_TRACING = "false"` and reboot. Traces already sent stay in LangSmith
until you delete them there.

### If an upload fails

The page shows the reason. For details, open the app as its owner, choose **Manage app** in the
lower-right corner, and look in the log for a line starting with `upload failed`:

```text
doc_agent.services.uploads: upload failed: error=LLMError cause=ClientError stage=embed file="paper.pdf" bytes=2215244 chunks=88
```

`error` and `cause` are exception types. The line never contains file content, keys or addresses.
`stage` shows where the upload stopped:

| Stage | What to check |
|---|---|
| `read` | The file itself, or a limit that refused it. `error=ModuleNotFoundError` means that a package is missing from [requirements.txt](requirements.txt). |
| `chunk` | The file has no text, for example because it is a scan. |
| `embed` | The Gemini key and its quota. `error=RequestDeadlineExceeded` means the upload took longer than `DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS`. |
| `store` | Whether the Supabase project is paused, and its URL and key. |

### Good to know

- The app sleeps after 12 hours without visitors; anyone can wake it.
- Documents stay in Supabase. Conversations and the daily counts are lost whenever the app restarts.
- Supabase can pause an unused free project. The demo then shows an error until you resume it.
- The limits count questions. One question can take several LLM calls, and one summary 80 or more.
- Setting `DOC_AGENT_MAX_REQUESTS_PER_DAY = "0"` in Secrets stops all questions at once.

### Take it down or replace the keys

- **Take it down:** delete the app from its menu on share.streamlit.io, delete the demo's Gemini and
  Anthropic keys, then delete the Supabase demo project.
- **Replace a key:** create the new key, put it in the app's Secrets, reboot the app, check that it
  answers, then delete the old key. If a key has leaked, delete the old one first.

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
`python scripts\make_llm_comparison_figure.py` draws the Gemini vs Claude comparison
(cost, calls, tokens, key facts) from the four saved `eval\results\llm-*.json` files into
`docs\figures\fig-llm-comparison.png`, with its sources next to it; it stops with the name of
any missing field instead of guessing.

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
