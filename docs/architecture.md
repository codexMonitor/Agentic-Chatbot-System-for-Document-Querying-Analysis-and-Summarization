# Architecture

The interface, graph and provider-neutral service layers are wired as follows. The CLI
invokes the graph and ingestion directly; the UI uses an embedded client or the HTTP API,
both of which reach the shared application facade. Concrete providers are selected by the
service container. See [the system guide](SYSTEM_GUIDE.md) for details and limitations.

```mermaid
flowchart TD
    user[Local user]
    subgraph interface[Interface layer]
        cli[CLI]
        ui[Streamlit UI]
        embedded[In-process client]
        http[HTTP client]
        api[FastAPI]
        facade[Application facade]
        ui --> embedded --> facade
        ui --> http --> api --> facade
    end
    subgraph agent[Agent graph layer]
        workflow[LangGraph workflow]
        checkpoint[SQLite checkpointer]
        workflow --> checkpoint
    end
    subgraph services[Services layer]
        container[Service container]
        ingestion[Ingestion]
        store[Vector store interface]
        llm[LLM interface]
        embedder[Embedder interface]
        container --> store
        container --> llm
        container --> embedder
        ingestion --> store
        store -. persistent vector stores .-> embedder
    end
    user --> cli
    user --> ui
    cli --> ingestion
    cli --> workflow
    facade --> ingestion
    facade --> workflow
    workflow --> store
    workflow --> llm
```

The actual node and edge diagram is generated offline from the compiled graph:
[graph.mmd](graph.mmd). Its routes are rewrite, router, then chat, QA, analysis, or
summarize. Conversation checkpoints are separate from the document store.

## Ingestion pipeline

```mermaid
flowchart TD
    input[CLI file or uploaded document] --> validate[Validate type and size]
    validate --> kind{File type}
    kind -->|TXT, MD, PDF, DOCX| extract[Extract text]
    extract --> split[Overlapping character chunks]
    kind -->|CSV, XLSX| tables[Parse bounded tables]
    tables --> rows[Group rows with headers and citations]
    split --> chunks[Document chunks]
    rows --> chunks
    chunks --> add[Store add or replace by source]
    add --> memory[In-memory store]
    add --> vectors[Chroma or Supabase store]
    vectors --> embed[Embed chunks for vector storage]
```

Table parsing preserves row references; XLSX formulas use saved cached values, and
image-only PDFs require OCR. Persistent vector stores use the configured embedder;
the in-memory store uses word-overlap search instead. See
[ingestion.py](../src/doc_agent/services/ingestion.py) and
[vectorstore.py](../src/doc_agent/services/vectorstore.py).
