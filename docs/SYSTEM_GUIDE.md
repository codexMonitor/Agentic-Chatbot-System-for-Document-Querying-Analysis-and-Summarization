# System guide

This guide describes the checked-in implementation, not a promise that every model answer is
correct. Code references give a file and a function or class; paths in links are relative to this
guide. The final section compares the implementation with the project specification.

## 1. One-page overview

The project is a document assistant for a local user. The user adds documents, then asks
questions, requests an analysis, or asks for a summary. It also handles greetings and questions
about using the assistant. The command-line interface, browser interface, and HTTP API all use
the same document and graph services ([cli.py](../src/doc_agent/cli.py): `main`;
[app_service.py](../src/doc_agent/app_service.py): `DocAgentApp`;
[ui/app.py](../src/doc_agent/ui/app.py): `main`).

**Retrieval-augmented generation (RAG)** means finding relevant document passages first and
giving them to a language model to answer. A **language model** (LLM) generates text from a
prompt, an instruction plus input. An **embedding** is a list of numbers representing text for
similarity search. A **chunk** is a small portion of a document. A **vector store** saves or
searches such representations. Citations link numbered excerpts in a reply to their source;
they are not proof that the reply is correct
([qa.py](../src/doc_agent/nodes/qa.py): `make_qa`;
[base.py](../src/doc_agent/services/base.py): `Chunk`, `Embedder`, `VectorStore`;
[_utils.py](../src/doc_agent/nodes/_utils.py): `format_context`, `source_refs`).

```mermaid
flowchart TD
    U[Local user] --> UI[Streamlit browser interface]
    U --> CLI[Command line]
    UI --> CLIENT[Embedded client or HTTP client]
    CLIENT --> APP[Application facade]
    CLI --> INGEST[Document ingestion]
    APP --> INGEST
    APP --> GRAPH[LangGraph workflow]
    CLI --> GRAPH
    INGEST --> STORE[Document store]
    STORE --> GRAPH
    GRAPH --> LLM[Chat language model]
    GRAPH --> CHECK[Conversation checkpoints in SQLite]
    INGEST --> EMBED[Embedding model when using a vector store]
    EMBED --> STORE
```

The diagram omits external network connections: Gemini and Anthropic are remote model
providers; Supabase is a remote database. Memory and fake services are local alternatives
([container.py](../src/doc_agent/services/container.py): `build_services`;
[llm.py](../src/doc_agent/services/llm.py): `LLM_PROVIDERS`;
[embeddings.py](../src/doc_agent/services/embeddings.py): `EMBEDDERS`).

## 2. Repository map

| Location | Purpose |
|---|---|
| [README.md](../README.md) | Setup, usage, and operating notes. |
| [AGENTS.md](../AGENTS.md) | Repository instructions for coding agents. |
| [CAPSTONE_PROCEDURES.md](CAPSTONE_PROCEDURES.md) | Phase-by-phase project specification. |
| [pyproject.toml](../pyproject.toml) | Package dependencies, extras, scripts, lint and test settings. |
| [.env.example](../.env.example) | Example environment-variable names and placeholders, not actual secrets. |
| [data](../data) | Small sample document. |
| [src/doc_agent](../src/doc_agent) | Application package. |
| [config.py](../src/doc_agent/config.py) | Settings and environment loading. |
| [state.py](../src/doc_agent/state.py) | Shared graph state. |
| [graph.py](../src/doc_agent/graph.py) | Graph construction and checkpointers. |
| [prompts.py](../src/doc_agent/prompts.py) | Instructions and payload templates for model tasks. |
| [nodes](../src/doc_agent/nodes) | Graph steps for rewriting, routing and answering. |
| [services](../src/doc_agent/services) | Interfaces, ingestion, providers, stores and errors. |
| [app_service.py](../src/doc_agent/app_service.py) | Shared application facade. |
| [api](../src/doc_agent/api) | FastAPI routes, request/response schemas and dependencies. |
| [ui](../src/doc_agent/ui) | Streamlit UI and its two client implementations. |
| [cli.py](../src/doc_agent/cli.py) | Interactive terminal entry point. |
| [studio.py](../src/doc_agent/studio.py) | Graph exposed to LangGraph Studio. |
| [eval](../src/doc_agent/eval) | Evaluation runner and metrics implementation. |
| [tests](../tests) | Offline tests and opt-in real-provider tests. |
| [eval](../eval) | Evaluation datasets, source materials and saved results. |
| [docs](.) | Guides, experiment notes, database SQL and project records. |
| [adr](adr) | Architecture decision records (ADRs): decisions and their reasons. |
| [sprints](sprints) | Sprint planning and retrospective records. |
| [scripts/export_graph.py](../scripts/export_graph.py) | Exports the graph diagram. |
| [langgraph.json](../langgraph.json) | Registers the Studio graph. |

Suggested reading order: [README.md](../README.md), [config.py](../src/doc_agent/config.py),
[base.py](../src/doc_agent/services/base.py), [ingestion.py](../src/doc_agent/services/ingestion.py),
[state.py](../src/doc_agent/state.py), [graph.py](../src/doc_agent/graph.py),
[prompts.py](../src/doc_agent/prompts.py), [qa.py](../src/doc_agent/nodes/qa.py),
[app_service.py](../src/doc_agent/app_service.py), and
[eval/README.md](../eval/README.md).

## 3. The LangGraph graph

LangGraph runs a **state graph**: named steps called nodes read shared state and return updates;
edges determine the next step. A conditional edge selects one of several paths
([graph.py](../src/doc_agent/graph.py): `build_graph`, `route_by_intent`).

```mermaid
flowchart TD
    START([Start]) --> rewrite[rewrite]
    rewrite --> router[router]
    router -->|chat| chat[chat]
    router -->|qa| qa[qa]
    router -->|analysis| analysis[analysis]
    router -->|summarize| summarize[summarize]
    chat --> END([End])
    qa --> END
    analysis --> END
    summarize --> END
```

The generated graph is also in [graph.mmd](graph.mmd)
([export_graph.py](../scripts/export_graph.py): `main`).

### State

All fields are optional in the type definition. The `messages` field uses LangGraph's
`add_messages` reducer, which combines message updates rather than replacing the entire list.
The other fields hold the latest values
([state.py](../src/doc_agent/state.py): `AgentState`).

| Field | Contents | Writer |
|---|---|---|
| `messages` | User and assistant messages in the conversation. | Caller supplies user messages; answer nodes use [_utils.py](../src/doc_agent/nodes/_utils.py): `reply` to append an assistant message. |
| `standalone_question` | Latest question rewritten to stand alone, or the original. | [rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite`. |
| `intent` | `chat`, `qa`, `analysis`, or `summarize`. | [router.py](../src/doc_agent/nodes/router.py): `make_router`. |
| `context` | The `Chunk` objects used by the current answer. | [qa.py](../src/doc_agent/nodes/qa.py): `make_qa`; [analysis.py](../src/doc_agent/nodes/analysis.py): `make_analysis`; [summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize`; [chat.py](../src/doc_agent/nodes/chat.py): `make_chat` clears it. |
| `sources` | Numbered source dictionaries with `n`, `source` and zero-based `position`. | QA and analysis populate it; chat, summary and error/empty paths clear it via [_utils.py](../src/doc_agent/nodes/_utils.py): `reply`, `guard_llm_errors`. |
| `answer` | Latest assistant answer as text. | The four answer nodes via [_utils.py](../src/doc_agent/nodes/_utils.py): `reply`. |

### Nodes and prompts

All factories return a callable that receives state and produces updates. Their prompt
templates begin with a task name and a separator, which the offline fake uses to identify the
task ([prompts.py](../src/doc_agent/prompts.py); [llm.py](../src/doc_agent/services/llm.py):
`FakeLLM.invoke`).

| Node | Input and operation | Output and prompt purpose |
|---|---|---|
| `rewrite` | [rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite` takes the last user message and up to four previous **messages** by default, not four complete exchanges. Each earlier message is truncated at 600 characters. It skips the model on the first turn or when history is disabled. | Writes `standalone_question`. [prompts.py](../src/doc_agent/prompts.py): `REWRITE` asks for a same-language standalone question, resolving references without otherwise changing it. Empty output or `LLMError` falls back to the original. |
| `router` | [router.py](../src/doc_agent/nodes/router.py): `make_router` sends the standalone question to the model. `parse_intent` finds the first recognized intent word and defaults to `qa` when none is found. | Writes `intent`; an LLM failure also selects `qa`. [prompts.py](../src/doc_agent/prompts.py): `ROUTER` distinguishes greetings and usage help from document questions, comparisons and summaries; uncertainty should favor QA. |
| `chat` | [chat.py](../src/doc_agent/nodes/chat.py): `make_chat` sends the question without searching documents. | Writes `answer`, assistant message, empty `context` and `sources`. [prompts.py](../src/doc_agent/prompts.py): `CHAT` requests short help and instructs the model not to answer unrelated or document-content questions from its own knowledge. This instruction is not a deterministic security boundary. |
| `qa` | [qa.py](../src/doc_agent/nodes/qa.py): `make_qa` searches for up to `retrieval_k` chunks, default four. With no matches it gives a fixed no-results reply without an answer-model call. | Writes answer, context and sources. [prompts.py](../src/doc_agent/prompts.py): `QA` asks for answers only from numbered context, citations for facts, and the question's language. |
| `analysis` | [analysis.py](../src/doc_agent/nodes/analysis.py): `make_analysis` searches for twice `retrieval_k`, default eight; if search is empty, it uses the first stored chunks, up to that limit. An empty store produces a fixed reply. | Writes answer, context and sources. [prompts.py](../src/doc_agent/prompts.py): `ANALYSIS` asks for Summary, Key points, Evidence and Open questions, with evidence citations and no unsupported claims. |
| `summarize` | [summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize` reads **all** chunks and summarizes them in order using parallel workers and repeated grouping. It does not select a particular file or use the user's question to constrain the summary. | Writes answer and all chunks as context, but no sources. [prompts.py](../src/doc_agent/prompts.py): `SUMMARIZE_CHUNK` requests a short same-language partial; `SUMMARIZE_REDUCE` requests an ordered, coherent combined summary. |

[_utils.py](../src/doc_agent/nodes/_utils.py): `question_text` prefers the rewritten question.
`guard_llm_errors` converts surviving `LLMError`s in answer nodes into a friendly message and
clears context and sources; it has a specific summary-deadline message. It does not catch every
possible store or programming error. `timed` logs elapsed node time, even when a node fails.

## 4. End-to-end flows

### A. Upload and ingestion

1. In the UI, [ui/app.py](../src/doc_agent/ui/app.py): `main` sends selected files through its
   client; in HTTP mode [api/main.py](../src/doc_agent/api/main.py): `create_app` handles
   `POST /documents`. The CLI instead passes file paths to
   [cli.py](../src/doc_agent/cli.py): `_run`.
2. [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.upload_document` validates
   and hands the saved upload to the shared ingestion service.
3. [ingestion.py](../src/doc_agent/services/ingestion.py): `load_file_chunks` validates type and
   size. TXT and Markdown are read as UTF-8; PDF text is extracted with `pypdf`; DOCX paragraphs
   and tables are extracted with `python-docx`. Image-only PDFs need optical character
   recognition (OCR: converting images to text), which this loader does not perform.
4. `load_file_chunks` uses `_load_csv_chunks` for UTF-8 CSV, including a UTF-8 byte-order mark
   (BOM: an optional encoding marker), and `_load_xlsx_chunks` for Excel workbooks. Tables
   use the first nonempty row as the header, omit empty rows and columns, and preserve original
   row numbers. Hidden sheets are skipped by default. For merged cells, the top-left value is
   retained but not filled into the other cells. Formulas use saved cached results, not a
   calculation engine. Missing cached values cause a Python warning and stay blank.
5. For ordinary text, `split_text` uses overlapping character windows. Table files use
   `_make_row_chunks`, which groups whole rows and repeats the header. Each table chunk includes
   a `Citation:` line naming the file and data-row range, plus the sheet for Excel. A single
   oversized row can exceed the chunk-size target.
6. `ingest_file` calls the store's `add` with the source name and chunks. The store assigns
   positions starting at zero; adding the same source replaces its old chunks
   ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore.add`,
   `ChromaVectorStore.add`, `SupabaseVectorStore.add`).
7. Later, [_utils.py](../src/doc_agent/nodes/_utils.py): `source_refs` uses a table's
   `Citation:` line when present; otherwise it uses the file name. The source position still
   identifies the chunk, not a PDF page.

### B. Ask a document question

1. [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.chat` supplies a user message
   and thread ID to the graph. The CLI invokes the graph directly
   ([cli.py](../src/doc_agent/cli.py): `_chat_loop`).
2. [rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite` uses recent messages only
   when there is prior history. [router.py](../src/doc_agent/nodes/router.py): `make_router`
   chooses the route.
3. For QA, [qa.py](../src/doc_agent/nodes/qa.py): `make_qa` calls `store.search` with the
   standalone question. A **retriever** is this search component: it returns candidate chunks,
   not an answer.
4. `make_qa` numbers the returned chunks and sends them and the question to the model.
   [_utils.py](../src/doc_agent/nodes/_utils.py): `check_citations` checks whether numeric
   markers refer to existing sources; `warn_invalid_citations` logs invalid numbers but does not
   fix the answer or verify that the evidence supports it.
5. The graph returns the reply and source list; the UI and CLI display sources separately
   ([ui/app.py](../src/doc_agent/ui/app.py): `main`;
   [cli.py](../src/doc_agent/cli.py): `_chat_loop`).

### C. Summarize a large document

1. [router.py](../src/doc_agent/nodes/router.py): `make_router` selects `summarize`;
   [summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize` obtains every stored
   chunk, including chunks of other documents in the same store.
2. **Map-reduce** means first processing each piece independently (map), then combining the
   partial results repeatedly (reduce). The map makes one model call per chunk. `_parallel_map`
   runs up to two workers by default and preserves input order.
3. The reducer groups consecutive partials, eight by default, and calls the model once for each
   group containing at least two items. A one-item group is carried forward without a call.
   Repeat until one summary remains. For 100 chunks and groups of eight this is 100 map calls
   plus 16 reduce calls, or 116 successful calls, before routing, follow-up rewriting or retries
   ([test_summarize.py](../tests/test_summarize.py): `test_hundred_chunks_are_all_summarized_without_truncation`).
4. An empty store makes zero summary calls; one chunk needs one map call and no reduce call.
   A worker failure after provider retries ends the summary; pending work is cancelled where
   possible, but work already running may still finish
   ([summarize.py](../src/doc_agent/nodes/summarize.py): `_parallel_map`, `make_summarize`).
5. For facade requests the default overall budget is 600 seconds for summaries, versus 120 for
   other chat routes, and each provider request has a 60-second default timeout. A deadline is
   a time budget, not a guarantee that every external operation can be interrupted instantly
   ([app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.chat`;
   [errors.py](../src/doc_agent/services/errors.py): `request_deadline`, `call_with_retry`).

### D. Request analysis

1. [router.py](../src/doc_agent/nodes/router.py): `make_router` classifies comparisons,
   extraction and similar requests as `analysis` when the model follows its prompt.
2. [analysis.py](../src/doc_agent/nodes/analysis.py): `make_analysis` retrieves up to twice
   the QA limit. If there are no search matches it falls back to the first stored chunks; if
   there are none it reports that no documents have been ingested.
3. `make_analysis` asks for four structured sections and attaches numbered sources. Citation
   range checking is advisory, not fact checking
   ([_utils.py](../src/doc_agent/nodes/_utils.py): `warn_invalid_citations`).

### E. Follow up in the same thread

1. A **thread** is a conversation identified by a `thread_id`. A **checkpointer** saves graph
   state for that ID, including messages and retrieved `Chunk` objects
   ([graph.py](../src/doc_agent/graph.py): `sqlite_checkpointer`, `_make_serde`).
2. [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.chat` invokes the graph with
   the same ID. The saved messages are combined with the new user message.
3. [rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite` asks the model to resolve
   references from the last configured number of messages; on failure it keeps the original.
   This adds one model call to a follow-up, not to the first message.
4. [router.py](../src/doc_agent/nodes/router.py): `make_router`, followed by the chosen answer
   node, uses the rewritten text. Persistence depends on reusing the same SQLite file and thread
   ID, not on the document store persisting
   ([test_rewrite.py](../tests/test_rewrite.py): `test_history_survives_a_rebuilt_graph_on_the_same_sqlite_file`).

[app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.list_threads`, `get_thread`
derive the title from the first user message, use the checkpoint creation time as the update
date, and sort newest first. `delete_thread` deletes the saved thread. The UI displays the date
in local time ([ui/app.py](../src/doc_agent/ui/app.py): `_format_thread_date`).

## 5. Retrieval details

An embedding model converts text into numerical vectors; similar vectors can be searched by
cosine distance, a measure based on their direction. A **reranker** would reorder initial
results with a second relevance model. This implementation has no reranker or user-selected
source filter in the store interface
([base.py](../src/doc_agent/services/base.py): `Embedder`, `VectorStore`;
[vectorstore.py](../src/doc_agent/services/vectorstore.py): `search` methods).

| Store | How retrieval and storage work |
|---|---|
| Memory | [vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore.search` counts overlapping lowercased word tokens after removing stopwords, drops zero matches and breaks ties by insertion order. It does not use embeddings and is lost on restart. |
| Chroma | `ChromaVectorStore` persists a local collection under the configured directory. It embeds each chunk and query, stores text plus source and position, and returns up to `k` nearest vectors using cosine distance. It has no relevance threshold, so unrelated queries can still return weak matches. |
| Supabase | `SupabaseVectorStore` uses a remote PostgreSQL database with pgvector, an extension for storing and comparing vectors. [supabase.sql](supabase.sql): `doc_agent_match_chunks` searches within a collection using cosine distance, then source and position for ties. The supplied 3072-dimensional schema uses exact search without an approximate vector index. `all_chunks` fetches pages of 1,000. |

[embeddings.py](../src/doc_agent/services/embeddings.py): `FakeEmbedder` uses normalized
64-dimensional deterministic hashed word vectors; `GeminiEmbedder` uses the configured Gemini
model and batches up to 100 texts by default. The example real embedding model is
`gemini-embedding-001`; the code default is fake with an empty model, not Gemini
([config.py](../src/doc_agent/config.py): `Settings`).

**Re-indexing** means rebuilding stored vectors from the documents. Both persistent stores
compare their recorded embedding provider/model identity with the configured identity and
raise `IndexMismatchError` on mismatch; they do not silently mix incompatible vectors
([vectorstore.py](../src/doc_agent/services/vectorstore.py): `ChromaVectorStore.__init__`,
`SupabaseVectorStore.__init__`; [container.py](../src/doc_agent/services/container.py):
`_make_store`). Switching only the chat model does not change embeddings.

QA asks for `k=4` by default; analysis asks for `2*k`; summaries read all chunks. Numbering
starts at one in a prompt, but `position` is zero-based. `source_refs` can substitute a table
row label for the file name. Checking a marker only checks its numeric range, not relevance or
truth ([graph.py](../src/doc_agent/graph.py): `build_graph`;
[_utils.py](../src/doc_agent/nodes/_utils.py): `format_context`, `source_refs`,
`check_citations`).

## 6. Model layer

[llm.py](../src/doc_agent/services/llm.py): `LLM_PROVIDERS` registers `fake`, `gemini` and
`anthropic`; [embeddings.py](../src/doc_agent/services/embeddings.py): `EMBEDDERS` registers
`fake` and `gemini`. [container.py](../src/doc_agent/services/container.py): `_lookup`,
`build_services` chooses implementations from settings. Unknown names produce an error listing
the available registry entries.

| Adapter | Operation |
|---|---|
| `FakeLLM` | [llm.py](../src/doc_agent/services/llm.py): `FakeLLM.invoke` interprets task headers and returns deterministic offline responses; it is a test tool, not a quality substitute for a real model. |
| Gemini | `GeminiLLM.invoke` uses the Google SDK and the configured chat model. [embeddings.py](../src/doc_agent/services/embeddings.py): `GeminiEmbedder.embed` separately embeds text. |
| Anthropic | [llm.py](../src/doc_agent/services/llm.py): `AnthropicLLM.invoke`, `_generate` use the Messages API, send a user message and request up to 1,024 output tokens. The default model name is unverified; check it with the provider before use. |

An adapter reads its key from the environment, not from `Settings`
([_gemini.py](../src/doc_agent/services/_gemini.py): `make_gemini_client`;
[llm.py](../src/doc_agent/services/llm.py): `AnthropicLLM`). The UI lists configured providers;
the API can request a provider and model per chat. The UI offers provider choices, not a free
model-name input. A selected chat model does not select the embedding model
([container.py](../src/doc_agent/services/container.py): `available_chat_providers`,
`select_chat_settings`; [ui/app.py](../src/doc_agent/ui/app.py): `main`).

**Rate limiting** is a provider's cap on request frequency. [errors.py](../src/doc_agent/services/errors.py):
`call_with_retry` retries only marked retryable errors or HTTP-like statuses 429, 500, 502, 503
and 504. The default eight retries mean at most nine attempts. `retry_after_from` extracts the
largest positive server wait hint; otherwise `_wait_s` uses exponential backoff from one second,
adds up to 25% jitter, and caps each wait at 60 seconds. Authentication and credit errors are
not retried ([llm.py](../src/doc_agent/services/llm.py): `_raise_access_error`).
Nodes do not wrap a second retry loop around the adapters.

`request_deadline` and `call_with_retry` share remaining time across calls and waits; adapters
cap individual chat-call timeouts by the remaining budget. The intent chooses the chat or
summary budget. Gemini embedding calls use retry limits, but not the chat-request deadline
([errors.py](../src/doc_agent/services/errors.py): `request_deadline`, `set_request_intent`,
`request_remaining_s`; [llm.py](../src/doc_agent/services/llm.py):
`GeminiLLM._generate_content`, `AnthropicLLM._generate`;
[embeddings.py](../src/doc_agent/services/embeddings.py): `GeminiEmbedder._embed_content`).

## 7. Service layer and interfaces

[app_service.py](../src/doc_agent/app_service.py): `DocAgentApp` is the facade: one small
application-facing API for uploads, document management, chat and conversations. It keeps
transport details out of the graph and can build a graph for a requested chat provider/model
while sharing the checkpointer.

### HTTP API

[api/main.py](../src/doc_agent/api/main.py): `create_app` implements these routes. FastAPI
validates request schemas in [schemas.py](../src/doc_agent/api/schemas.py); malformed requests
can return 422. Other unexpected errors are not guaranteed to have the friendly response
shape.

| Method and path | Purpose | Notable errors |
|---|---|---|
| `GET /health` | Health response. | Unexpected server failure. |
| `POST /documents` | Multipart upload; returns source and chunk count. | 415 unsupported type, 413 too large, 400 other invalid document. |
| `GET /documents` | List indexed source names. | Store failure. |
| `DELETE /documents/{source}` | Delete one source; returns removed chunk count, including zero. | Store failure. |
| `POST /chat` | Ask with thread ID, message and optional provider/model; returns intent, answer, sources, provider and model. | 400 invalid selection/input, 403 provider access, 422 schema validation; a friendly model-failure answer can instead be a normal response. |
| `GET /providers` | List selectable configured chat providers and models. | Configuration failure. |
| `GET /threads` | List conversation summaries. | Checkpointer failure. |
| `GET /threads/{thread_id}` | Retrieve a conversation. | 404 if missing. |
| `DELETE /threads/{thread_id}` | Delete a conversation. | 404 if missing. |

### CLI

[cli.py](../src/doc_agent/cli.py): `main`, `_run`, `_chat_loop` accept zero or more files,
`--thread` (default `cli`) and `--verbose`/`-v`. Files that fail validation are reported and
skipped; questions continue until `quit`, `exit` or end of input. The answer's intent and
available sources are printed. Example from the repository root:

```powershell
python -m doc_agent --thread study data\sample.txt
```

### Streamlit UI

Streamlit is the Python browser-interface framework. [ui/app.py](../src/doc_agent/ui/app.py):
`create_client` chooses embedded mode, which calls the facade in the UI process, or HTTP mode,
which needs a separately running API. The common client interface keeps the page logic shared.
The sidebar has a provider selector, upload and document deletion controls, and conversation
list, reopen, delete and new-conversation controls. The main pane displays messages, the model
label, expandable sources, a chat input and a waiting indicator. No providers disables chat;
errors are displayed to the user (`main`, `InProcessClient`, `HTTPClient`).
The selector initially uses the first available provider, with Gemini ordered first if configured;
it does not explicitly initialize to the configured default provider
([container.py](../src/doc_agent/services/container.py): `available_chat_providers`;
[ui/app.py](../src/doc_agent/ui/app.py): `main`).

See [README.md](../README.md) and [demo.md](demo.md) for launch and demo steps. For example:

```powershell
uvicorn doc_agent.api.main:app --reload
streamlit run src\doc_agent\ui\app.py
```

The API is needed by the UI only in HTTP mode; the default UI mode is embedded
([config.py](../src/doc_agent/config.py): `Settings`; [ui/app.py](../src/doc_agent/ui/app.py):
`create_client`).

## 8. Configuration

[config.py](../src/doc_agent/config.py): `load_settings` reads a `.env` file in the current
working directory without overriding variables already in the process environment. Defaults
below are code defaults, not values from a personal `.env`. Numeric parsing errors are not
silently repaired. See [.env.example](../.env.example) for placeholders.

| Environment variable | Code default | Meaning and reader |
|---|---|---|
| `DOC_AGENT_LLM_PROVIDER` | `fake` | Chat adapter; `load_settings`, [container.py](../src/doc_agent/services/container.py): `_make_llm`. |
| `DOC_AGENT_LLM_MODEL` | empty | Chat model for Gemini; `load_settings`, [llm.py](../src/doc_agent/services/llm.py): `GeminiLLM`. |
| `DOC_AGENT_ANTHROPIC_MODEL` | `claude-haiku-5-5` | Anthropic default, unverified; `load_settings`, `AnthropicLLM`. |
| `DOC_AGENT_EMBEDDING_PROVIDER` | `fake` | Embedding adapter; `load_settings`, [container.py](../src/doc_agent/services/container.py): `_make_embedder`. |
| `DOC_AGENT_EMBEDDING_MODEL` | empty | Embedding model and index identity; `load_settings`, [embeddings.py](../src/doc_agent/services/embeddings.py): `GeminiEmbedder`. |
| `DOC_AGENT_VECTOR_STORE` | `memory` | `memory`, `chroma` or `supabase`; `load_settings`, [container.py](../src/doc_agent/services/container.py): `_make_store`. |
| `DOC_AGENT_PERSIST_DIR` | `.doc_agent_data` | Local store and default checkpoint directory; `load_settings`, [vectorstore.py](../src/doc_agent/services/vectorstore.py): `ChromaVectorStore`, `Settings.checkpoint_path`. |
| `DOC_AGENT_CHECKPOINT_DB` | empty | Override checkpoint file; empty uses `checkpoints.sqlite` under persistence directory; `load_settings`, `Settings.checkpoint_path`. |
| `DOC_AGENT_MAX_UPLOAD_MB` | `20` | File-size limit; `load_settings`, [ingestion.py](../src/doc_agent/services/ingestion.py): `_validate_file`, [api/main.py](../src/doc_agent/api/main.py): `create_app`. |
| `DOC_AGENT_MAX_TABLE_ROWS` | `20000` | Maximum spreadsheet/CSV rows; `load_settings`, [ingestion.py](../src/doc_agent/services/ingestion.py): `_load_csv_chunks`, `_preflight_xlsx`. |
| `DOC_AGENT_MAX_TABLE_CELLS` | `200000` | Maximum table cells; same readers as row limit. |
| `DOC_AGENT_INCLUDE_HIDDEN_SHEETS` | `false` | Include hidden workbook sheets when enabled; `load_settings`, [ingestion.py](../src/doc_agent/services/ingestion.py): `_load_xlsx_chunks`. |
| `DOC_AGENT_CHUNK_SIZE` | `500` | Character target for chunks; `load_settings`, [ingestion.py](../src/doc_agent/services/ingestion.py): `load_file_chunks`. |
| `DOC_AGENT_CHUNK_OVERLAP` | `50` | Overlap in ordinary text windows; `load_settings`, `split_text`; table grouping does not use it. |
| `DOC_AGENT_RETRIEVAL_K` | `4` | QA candidate count; analysis uses twice this; `load_settings`, [graph.py](../src/doc_agent/graph.py): `build_graph`. |
| `DOC_AGENT_LLM_TIMEOUT_S` | `60` | Individual provider request timeout in seconds; `load_settings`, [llm.py](../src/doc_agent/services/llm.py): `GeminiLLM`, `AnthropicLLM`. |
| `DOC_AGENT_LLM_MAX_RETRIES` | `8` | Maximum retries after first attempt; `load_settings`, [errors.py](../src/doc_agent/services/errors.py): `call_with_retry`. |
| `DOC_AGENT_CHAT_TIMEOUT_S` | `120` | Default facade chat-request budget in seconds; `load_settings`, [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.chat`. |
| `DOC_AGENT_SUMMARIZE_TIMEOUT_S` | `600` | Facade summary-request budget in seconds; `load_settings`, `DocAgentApp.chat`. |
| `DOC_AGENT_SUMMARIZE_WORKERS` | `2` | Parallel summary worker count; `load_settings`, [summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize`. |
| `DOC_AGENT_SUMMARIZE_GROUP_SIZE` | `8` | Maximum partials in each reduce group; `load_settings`, `make_summarize`. |
| `DOC_AGENT_REWRITE_HISTORY_TURNS` | `4` | Number of previous messages used in rewrite; zero disables it; `load_settings`, [rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite`. |
| `DOC_AGENT_MODE` | `embedded` | UI client mode, `embedded` or `http`; `load_settings`, [ui/app.py](../src/doc_agent/ui/app.py): `create_client`. |
| `DOC_AGENT_API_URL` | `http://127.0.0.1:8000` | HTTP API base URL; `load_settings`, `HTTPClient`. |
| `DOC_AGENT_UI_TIMEOUT_S` | larger of `660` and summary timeout + 60 | HTTP UI timeout in seconds; must exceed the summary budget; `load_settings`, `create_client`. |
| `GEMINI_API_KEY` **secret** | unset | Gemini credential; [_gemini.py](../src/doc_agent/services/_gemini.py): `make_gemini_client`, [container.py](../src/doc_agent/services/container.py): `available_chat_providers`. |
| `ANTHROPIC_API_KEY` **secret** | unset | Anthropic credential; [llm.py](../src/doc_agent/services/llm.py): `AnthropicLLM`, [container.py](../src/doc_agent/services/container.py): `available_chat_providers`. |
| `SUPABASE_URL` | unset | Remote database project URL; [vectorstore.py](../src/doc_agent/services/vectorstore.py): `SupabaseVectorStore.__init__`. Treat it as sensitive deployment information. |
| `SUPABASE_API_KEY` **secret** | unset | Server-side Supabase service key; `SupabaseVectorStore.__init__`. Never expose it to browser users. |
| `LANGSMITH_TRACING` | off unless enabled | Enables LangSmith SDK tracing; instrumentation in [llm.py](../src/doc_agent/services/llm.py): `GeminiLLM`, `AnthropicLLM`, and [embeddings.py](../src/doc_agent/services/embeddings.py): `GeminiEmbedder`. |
| `LANGSMITH_API_KEY` **secret** | unset | LangSmith credential consumed by its SDK; the same instrumentation applies. |
| `LANGSMITH_PROJECT` | SDK default if unset | LangSmith project selection consumed by its SDK; see [README.md](../README.md). |
| `LANGSMITH_TRACING_V2`, `LANGCHAIN_TRACING_V2` | SDK-dependent | Legacy tracing controls removed by the test fixture; first-party application code does not read them directly ([conftest.py](../tests/conftest.py): `force_langsmith_tracing_off`). |
| `DOC_AGENT_RUN_REAL` | unset | Only `1` enables tests marked `real`; [conftest.py](../tests/conftest.py): `pytest_collection_modifyitems`. |

## 9. Data and persistence

| Data | Location and lifetime |
|---|---|
| Indexed chunks and vectors | Memory store is process-local; Chroma persists in its configured local directory; Supabase persists in its remote tables ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore`, `ChromaVectorStore`, `SupabaseVectorStore`). |
| Conversation messages and graph state | SQLite at `Settings.checkpoint_path` by default, including context; persists if the file and thread ID are reused. Studio explicitly compiles without this application's checkpointer ([graph.py](../src/doc_agent/graph.py): `build_graph`, `sqlite_checkpointer`; [studio.py](../src/doc_agent/studio.py): `graph`). |
| Uploaded originals | [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.upload_document` writes a basename into a new temporary directory, ingests it, and removes that temporary directory when the operation exits. It does not maintain a permanent uploads folder; indexed chunks persist separately as configured. |
| Logs | Standard Python logging is used; CLI verbose mode configures output to stderr. No application log file is configured by these entry points ([cli.py](../src/doc_agent/cli.py): `main`; [_utils.py](../src/doc_agent/nodes/_utils.py): `timed`). |
| Evaluation results | JSON files written to the selected output location remain on disk ([runner.py](../src/doc_agent/eval/runner.py): `main`, `run_evaluation`). |

To reset one indexed document, use the UI delete control or the document delete API. To reset a
conversation, use the UI or thread delete API. To reset a whole local index or checkpoint,
first stop the app, back up anything needed, then remove the specific configured local store
or checkpoint file; do not assume resetting local files deletes Supabase data. For an embedding
change, clear the affected persistent collection or restore the old embedding identity, then
re-ingest as appropriate ([vectorstore.py](../src/doc_agent/services/vectorstore.py):
`delete`, `ChromaVectorStore.__init__`, `SupabaseVectorStore.__init__`;
[app_service.py](../src/doc_agent/app_service.py): `delete_thread`).

## 10. Evaluation

Evaluation measures behavior on saved questions, not real-world correctness in general.
[dataset.jsonl](../eval/dataset.jsonl) is the main question set;
[dataset_excel.jsonl](../eval/dataset_excel.jsonl) contains spreadsheet examples.
The evaluation documents are in [eval/docs](../eval/docs), including
[sample_financial_report.xlsx](../eval/docs/sample_financial_report.xlsx); the PDF may need to
be supplied separately in a clean checkout.
JSONL means one JSON object per line. [seed_questions.md](../eval/seed_questions.md) holds
the source questions; [eval/README.md](../eval/README.md) explains the dataset and warns that
reference answers require human review. A row has an ID, question, reference answer, expected
source documents and intent; optional `key_facts` are literal checks
([runner.py](../src/doc_agent/eval/runner.py): `_read_dataset`).

| Metric | Plain meaning |
|---|---|
| Intent accuracy | Fraction of evaluated questions where the router selected the expected route ([metrics.py](../src/doc_agent/eval/metrics.py): `calculate_metrics`). |
| Retrieval hit rate | Fraction whose retrieved chunks include at least one expected source file; this does not prove that the correct passage was found (`calculate_metrics`). |
| Invalid citation rate | Invalid numeric citation markers divided by all numeric citation markers; no markers gives zero, which does not mean citations are complete (`calculate_metrics`). |
| Latency | Average elapsed time per question and mean recorded time per node (`calculate_metrics`). |
| Key-fact answer/context rates | For rows with expected facts, fraction of normalized literal fact strings found in the answer or retrieved context, averaged over such rows. This is not semantic grading; missing facts are also recorded ([metrics.py](../src/doc_agent/eval/metrics.py): `calculate_key_fact_metrics`). |
| Faithfulness | A Ragas judge estimates whether the answer is supported by its context ([runner.py](../src/doc_agent/eval/runner.py): `_judge_results`). |
| Answer relevance | The judge estimates how well the answer addresses the question (`_judge_results`). |
| Context relevance | The judge estimates how useful the retrieved context is to the question (`_judge_results`). |

**Ragas** is an optional evaluation library; here its judge uses a real Gemini configuration,
incurs extra model calls, and is off unless `--judge` is supplied. When unavailable or disabled,
the judge metrics are `null` with a status/reason
([runner.py](../src/doc_agent/eval/runner.py): `_judge_results`, `run_evaluation`).

From the repository root, an evaluation command is:

```powershell
$env:DOC_AGENT_LLM_PROVIDER = "fake"
$env:DOC_AGENT_EMBEDDING_PROVIDER = "fake"
$env:DOC_AGENT_VECTOR_STORE = "memory"
$env:LANGSMITH_TRACING = "false"
Remove-Item Env:LANGSMITH_TRACING_V2, Env:LANGCHAIN_TRACING_V2, Env:LANGSMITH_API_KEY -ErrorAction SilentlyContinue
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --out eval\results\my-run.json
```

The environment assignments above override `.env` for this PowerShell session and select fake,
memory-only services. Remove or change them deliberately when a real evaluation is intended.
Summaries are skipped unless `--include-summarize` is given.
`--limit`, `--k`, `--chunk-size` and `--chunk-overlap` control a run. The runner reports
estimated and actual pipeline LLM calls; these counts exclude embeddings and judge calls
([runner.py](../src/doc_agent/eval/runner.py): `main`, `_expected_llm_calls`, `_CountingLLM`).

To recalculate key-fact scores from existing results without calling providers:

```powershell
python -m doc_agent.eval rescore --results eval\results\baseline.json --dataset eval\dataset.jsonl --out eval\results\my-rescored.json
```

[runner.py](../src/doc_agent/eval/runner.py): `rescore_results` matches rows by ID and updates
key-fact results, preserving other metrics. Result JSON records run settings, counts, metrics,
judge status and per-question results including answer, context, sources and timing. It can
therefore contain document text and must be treated accordingly.

## 11. Testing

[pyproject.toml](../pyproject.toml) configures pytest and the `real` marker.
[conftest.py](../tests/conftest.py): `pytest_collection_modifyitems` skips marked tests unless
`DOC_AGENT_RUN_REAL=1`; its tracing fixture disables LangSmith for tests. Individual real
fixtures also require their provider credentials. Do not enable real tests for an offline run.

[llm.py](../src/doc_agent/services/llm.py): `FakeLLM`,
[embeddings.py](../src/doc_agent/services/embeddings.py): `FakeEmbedder` and
[vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore` support
offline tests. Tests also use scripted fakes, spies (objects that record calls), temporary files
and stub provider clients where needed. A fake cannot demonstrate real model quality.

```powershell
$env:DOC_AGENT_RUN_REAL = "0"
$env:LANGSMITH_TRACING = "false"
Remove-Item Env:LANGSMITH_TRACING_V2, Env:LANGCHAIN_TRACING_V2, Env:LANGSMITH_API_KEY -ErrorAction SilentlyContinue
ruff check .
pytest -q
pytest -q tests\test_graph.py tests\test_rewrite.py tests\test_router.py tests\test_chat.py tests\test_analysis.py tests\test_summarize.py tests\test_language_prompts.py
pytest -q tests\test_ingestion.py tests\test_vectorstore_contract.py tests\test_citations.py
pytest -q tests\test_api.py tests\test_ui.py tests\test_cli.py tests\test_memory.py
pytest -q tests\test_config.py tests\test_llm.py tests\test_errors.py tests\test_timing.py tests\test_tracing.py tests\test_studio.py
pytest -q tests\test_eval_dataset.py tests\test_eval_metrics.py tests\test_eval_runner.py tests\test_eval_rescore.py
```

The assignments above explicitly disable `real` tests and tracing for the session; selecting
real tests is a separate, deliberate operation and may use quota or incur charges. Tests which invoke `load_settings` or
the CLI must isolate the working directory and environment so a personal `.env` is not loaded
([test_memory.py](../tests/test_memory.py): `offline_cli`;
[test_cli.py](../tests/test_cli.py): `offline_env`).

## 12. Security and privacy

- Keep provider and Supabase keys in the local environment or an uncommitted `.env`, never in
  source code or a shared report. [config.py](../src/doc_agent/config.py): `load_settings` loads
  `.env`; provider adapters read keys directly. [errors.py](../src/doc_agent/services/errors.py):
  `mask_secrets` masks configured environment values ending in `API_KEY` when long enough, but
  masking is not a general guarantee that arbitrary sensitive data cannot leak.
- [llm.py](../src/doc_agent/services/llm.py): `GeminiLLM`, `AnthropicLLM` send prompts to the
  selected remote chat provider. QA and analysis prompts contain retrieved document excerpts;
  summary calls send all chunks in pieces; rewrite sends recent conversation excerpts.
  [embeddings.py](../src/doc_agent/services/embeddings.py): `GeminiEmbedder.embed` sends text
  to the embedding provider. Check provider terms before using private documents.
- [llm.py](../src/doc_agent/services/llm.py): trace helpers and
  [embeddings.py](../src/doc_agent/services/embeddings.py): trace helpers instrument model calls
  for LangSmith, a hosted tracing service. Tracing is off by default; enabling it can send
  prompts, document text and outputs to that service. Use public or sample documents.
- [_utils.py](../src/doc_agent/nodes/_utils.py): `timed`, `guard_llm_errors` log timings and
  masked errors; [router.py](../src/doc_agent/nodes/router.py): `make_router` logs intent.
  External libraries and server configuration can have additional logs; inspect deployment
  logging before using sensitive data.
- **Row-level security (RLS)** is a database rule restricting which rows a database role can
  access. [supabase.sql](supabase.sql) enables RLS, restricts ordinary roles and grants the
  service role access. A service key bypasses RLS: it must stay server-side. The current app
  does not implement login or per-user document isolation
  (  [0013 decision](adr/0013-supabase-pgvector.md); [api/main.py](../src/doc_agent/api/main.py):
  `create_app`).
- SQLite checkpoints, local indexes and evaluation result JSON can contain conversation or
  document text. Treat them as sensitive. The UI and API are intended for local use, not
  exposure to untrusted users without additional access controls
  ([app_service.py](../src/doc_agent/app_service.py): `DocAgentApp`;
  [runner.py](../src/doc_agent/eval/runner.py): `run_evaluation`).

## 13. Known limitations and open issues

| Limitation | Why it matters |
|---|---|
| Table arithmetic | Table chunks are text, not a spreadsheet calculation tool. A model can miscalculate totals, averages or growth; needed rows may not be retrieved ([ingestion.py](../src/doc_agent/services/ingestion.py): `_make_row_chunks`; [qa.py](../src/doc_agent/nodes/qa.py): `make_qa`). |
| Search relevance | Chroma and Supabase return nearest candidates without a threshold; a citation can point to an irrelevant chunk. Memory search can return nothing for a semantically related query with different words ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `search` methods; [known-issues.md](known-issues.md): KI-001). |
| Router variability | A real model may classify a request differently between runs; `parse_intent` falls back to QA on unrecognized output. The offline fake's keyword behavior is not proof of real routing accuracy ([router.py](../src/doc_agent/nodes/router.py): `parse_intent`, `make_router`; [test_router.py](../tests/test_router.py): `accuracy`). |
| Model output | Prompt instructions, citation range checks and structured headings do not guarantee faithful answers or correct citations ([prompts.py](../src/doc_agent/prompts.py): `QA`, `ANALYSIS`; [_utils.py](../src/doc_agent/nodes/_utils.py): `check_citations`). |
| Long summaries | All chunks from all indexed sources are summarized; many model calls can hit free-tier rate limits or the request deadline. There are no per-chunk citations in the final summary ([summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize`). |
| Follow-ups | Rewriting only sees limited, truncated history; it can misunderstand references. Summary does not use the question to focus or select a document ([rewrite.py](../src/doc_agent/nodes/rewrite.py): `make_rewrite`; [summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize`). |
| Document extraction | Image-only PDFs need OCR; formulas without cached values cannot be computed by the loader ([ingestion.py](../src/doc_agent/services/ingestion.py): `_load_pdf`, `_load_xlsx_chunks`). |
| Upload warnings | Missing-formula-cache warnings are Python warnings, not included in the upload API response; their visibility in the UI is unclear ([ingestion.py](../src/doc_agent/services/ingestion.py): `_load_xlsx_chunks`; [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.upload_document`). |
| Deadline | A blocking synchronous SDK call cannot be forcibly interrupted by the graph's before/after checks; the provider timeout and actual SDK behavior matter ([app_service.py](../src/doc_agent/app_service.py): `_DeadlineAwareLLM.invoke`; [llm.py](../src/doc_agent/services/llm.py): `GeminiLLM._generate_content`, `AnthropicLLM._generate`). |
| Isolation | There is no authentication or separate document space per user; a shared deployment would expose a shared corpus ([api/main.py](../src/doc_agent/api/main.py): `create_app`; [0013 decision](adr/0013-supabase-pgvector.md)). |
| External verification | The Anthropic default model name is unverified, and offline fakes do not verify a paid provider, remote database, or UI experience ([README.md](../README.md); [conftest.py](../tests/conftest.py): `pytest_collection_modifyitems`). |

## 14. Design decisions

An ADR records a choice, its context and consequences. The numbered decisions are:

| ADR | Why |
|---|---|
| [0001: LangGraph](adr/0001-langgraph.md) | Make routing, state and conversation memory explicit and extensible. |
| [0002: Service interfaces](adr/0002-service-interfaces.md) | Swap providers and run offline tests without coupling nodes to SDKs. |
| [0003: Scrum adaptation](adr/0003-scrum-adaptation.md) | Scale roles and ceremonies to a solo capstone. |
| [0004: LLM provider](adr/0004-llm-provider.md) | Use a development provider suitable for Vietnamese and English without initial cost. |
| [0005: Vector store and embeddings](adr/0005-vector-store-and-embeddings.md) | Separate chat from multilingual embeddings while providing local persistent retrieval. |
| [0006: Chunking](adr/0006-chunking.md) | Give excerpts stable source positions without language-specific sentence splitting. |
| [0007: Summarization](adr/0007-summarization-strategy.md) | Cover long documents without truncation while controlling concurrency. |
| [0008: Checkpointing](adr/0008-checkpointing.md) | Preserve conversations across restarts and keep tests isolated. |
| [0009: Error helpers](adr/0009-nodes-may-use-error-helpers.md) | Let nodes handle provider-neutral failures without importing provider SDKs. |
| [0010: Follow-up rewriting](adr/0010-follow-up-rewriting.md) | Make references in saved conversations usable as search queries. |
| [0011: Tracing and Studio](adr/0011-langsmith-tracing-and-studio.md) | Support inspection and debugging while keeping tracing opt-in. |
| [0012: Evaluation](adr/0012-evaluation-method.md) | Measure the system reproducibly while keeping costly judging optional. |
| [0013: Supabase](adr/0013-supabase-pgvector.md) | Meet the remote pgvector requirement while retaining local Chroma. |
| [0014: Chat model selection](adr/0014-chat-model-selection.md) | Switch chat providers without rebuilding embeddings. |
| [0015: Excel and CSV](adr/0015-excel-csv-ingestion.md) | Represent financial tables as bounded, independently understandable cited chunks. |

[0000-template.md](adr/0000-template.md) is the ADR template, not a decision;
[proposed.md](adr/proposed.md) lists proposals.

## 15. Glossary and comprehension check

### Glossary

| Term | Meaning |
|---|---|
| ADR | Architecture decision record: a written decision and its reasons. |
| API | Application programming interface: a defined way for software to request operations. |
| Checkpointer | Component that saves and restores graph state for a conversation thread. |
| Chunk | A document portion treated as a retrieval or summarization unit. |
| Citation | A numbered reference mapping an answer to a source chunk; not proof of correctness. |
| Embedding | Numerical representation of text used for similarity comparison. |
| Facade | A small interface that groups operations implemented by other components. |
| Intent | The router's selected category: chat, QA, analysis or summarize. |
| LLM | Large language model: a model that generates text from an input prompt. |
| Map-reduce | Process each piece, then repeatedly combine partial results. |
| Node | One named step in the state graph. |
| Prompt | Instructions and input sent to a language model. |
| RAG | Retrieval-augmented generation: retrieve evidence and supply it to the model. |
| Reranker | A second component that reorders retrieved candidates by relevance; not implemented here. |
| Retriever | The search component that selects candidate chunks. |
| RLS | Row-level security: database rules restricting access to rows. |
| Thread | A conversation identified by a thread ID. |
| Vector store | Storage and search over numerical text representations. |

### 10 questions to check you understood

1. **What happens before QA generates an answer?** The graph rewrites if needed, routes the
   request and retrieves chunks ([graph.py](../src/doc_agent/graph.py): `build_graph`;
   [qa.py](../src/doc_agent/nodes/qa.py): `make_qa`).
2. **Does a citation prove a claim?** No; the code checks marker ranges, not factual support
   ([_utils.py](../src/doc_agent/nodes/_utils.py): `check_citations`).
3. **Is memory search vector search?** No; it scores word overlap
   ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore.search`).
4. **What happens if the embedding model changes?** The persistent-store identity guard rejects
   incompatible saved vectors until the index is cleared or the old identity restored
   ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `ChromaVectorStore.__init__`,
   `SupabaseVectorStore.__init__`).
5. **How many summary calls for one chunk?** One map call and no reduce call
   ([summarize.py](../src/doc_agent/nodes/summarize.py): `make_summarize`).
6. **Does a thread ID select a document?** No; it selects saved conversation state, while
   document searches use the shared store ([app_service.py](../src/doc_agent/app_service.py):
   `DocAgentApp.chat`; [base.py](../src/doc_agent/services/base.py): `VectorStore.search`).
7. **Does switching chat provider require re-indexing?** No; embeddings are selected separately
   ([container.py](../src/doc_agent/services/container.py): `select_chat_settings`,
   `_make_embedder`).
8. **Does a restart preserve the memory store?** No; use a persistent store for indexed documents
   ([vectorstore.py](../src/doc_agent/services/vectorstore.py): `InMemoryVectorStore`).
9. **Are judge metrics free and offline by default?** They are disabled by default; enabling
   them needs additional real-provider calls ([runner.py](../src/doc_agent/eval/runner.py):
   `_judge_results`).
10. **Can this app safely be exposed to strangers as-is?** No; it lacks user authentication
    and isolates neither user documents nor conversations
    ([api/main.py](../src/doc_agent/api/main.py): `create_app`;
    [0013 decision](adr/0013-supabase-pgvector.md)).

## 16. Differences from the spec

The authoritative planning document is [CAPSTONE_PROCEDURES.md](CAPSTONE_PROCEDURES.md). Its
phase history contains older requirements and later amendments, so compare against the
applicable later task rather than treating every historical default as current.

| Specification | Actual code or status |
|---|---|
| T1.4/T4.6 describe Chroma as the development default. | [config.py](../src/doc_agent/config.py): `Settings` defaults to the in-memory store and fake providers; a user's environment can select Chroma. |
| T3.1 calls for analysis evidence sections and citations. | [prompts.py](../src/doc_agent/prompts.py): `ANALYSIS` asks for them, but [analysis.py](../src/doc_agent/nodes/analysis.py): `make_analysis` only checks citation numbers; it does not enforce the section structure or factual support. |
| T3.3 targets 20–25 main evaluation rows. | [dataset.jsonl](../eval/dataset.jsonl) contains 15; [eval/README.md](../eval/README.md) says the references still need human review. |
| T3.4 describes judging with a configured real LLM. | [runner.py](../src/doc_agent/eval/runner.py): `_judge_results` specifically requires Gemini and its configured model and embeddings, along with Ragas. |
| T4.5 asks for a bounded total chat wait. | [app_service.py](../src/doc_agent/app_service.py): `_DeadlineAwareLLM.invoke` checks before and after synchronous calls, but cannot interrupt a call that blocks beyond its SDK timeout. |
| T4.7 retains Gemini as the default. | [config.py](../src/doc_agent/config.py): `Settings` uses `fake` as the code default; [container.py](../src/doc_agent/services/container.py): `available_chat_providers` orders configured Gemini first in the UI. |
| T4.9 requires warnings when formula caches are missing. | [ingestion.py](../src/doc_agent/services/ingestion.py): `_load_xlsx_chunks` emits Python warnings, but [app_service.py](../src/doc_agent/app_service.py): `DocAgentApp.upload_document` does not return them; visible user notification is unclear. |
| T5 work is future work under the current Phase 4 plan. | Its planned final cost study, final evaluation and hosted demo should not be assumed present merely because the specification describes them; see the actual [eval results](../eval/results) and source. |
