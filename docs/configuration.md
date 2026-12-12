# Configuration

The main settings and the Supabase setup, moved from the [README](../README.md), which covers
installation.

The complete settings and placeholder values are in [.env.example](../.env.example). In particular:

| Variables | Purpose |
|---|---|
| `DOC_AGENT_LLM_PROVIDER`, `DOC_AGENT_LLM_MODEL`, `GEMINI_API_KEY` | Select Gemini chat and its model and key, or use `fake` offline. |
| `DOC_AGENT_ANTHROPIC_MODEL`, `ANTHROPIC_API_KEY` | Configure optional Anthropic chat. With `DOC_AGENT_LLM_PROVIDER=anthropic`, a Claude name in `DOC_AGENT_LLM_MODEL` also works if `DOC_AGENT_ANTHROPIC_MODEL` is not set. |
| `DOC_AGENT_EMBEDDING_PROVIDER`, `DOC_AGENT_EMBEDDING_MODEL` | Select Gemini embeddings or the offline `fake` embedder. |
| `DOC_AGENT_VECTOR_STORE`, `DOC_AGENT_PERSIST_DIR` | Select `memory`, `chroma`, or `supabase`; Chroma stores local data in the persistence directory. |
| `SUPABASE_URL`, `SUPABASE_API_KEY` | Supabase project URL and server-side secret key when using Supabase. |
| `DOC_AGENT_LLM_MAX_RETRIES`, `DOC_AGENT_SUMMARIZE_WORKERS` | Control provider retries and summary concurrency. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional tracing; off by default. |
| `DOC_AGENT_DEMO_MODE` | Public demo, read-only unless uploads are allowed; off by default. See [Hosting](hosting.md). |
| `DOC_AGENT_MAX_REQUESTS_PER_SESSION`, `DOC_AGENT_MAX_REQUESTS_PER_DAY`, `DOC_AGENT_MAX_SUMMARIES_PER_DAY`, `DOC_AGENT_MAX_CONCURRENT_REQUESTS`, `DOC_AGENT_MAX_QUESTION_CHARS` | Demo usage limits: 30, 300, 5, 2 and 1000. No effect outside demo mode. |
| `DOC_AGENT_DEMO_ALLOW_UPLOADS` | Lets demo visitors who enter the password upload documents; off by default, and ignored without `DOC_AGENT_APP_PASSWORD`. |
| `DOC_AGENT_DEMO_MAX_UPLOAD_MB`, `DOC_AGENT_DEMO_MAX_UPLOADED_DOCUMENTS` | Demo upload limits: 5 MB per file and 5 uploaded documents. |
| `DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH` | Lets demo visitors who enter the password choose the model; off by default, and ignored without `DOC_AGENT_APP_PASSWORD`. |
| `DOC_AGENT_GEMINI_MODEL` | Gemini model offered next to Claude when `DOC_AGENT_LLM_MODEL` holds a Claude name: `gemini-3.5-flash-lite`. |
| `DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS` | Time allowed for one demo upload, including waits for rate limits: 240 seconds. |
| `DOC_AGENT_DEMO_SEED_DOCUMENTS` | Pre-loaded demo documents that visitors cannot replace or delete, separated by semicolons. Absent: `2611.13436v1.pdf` is protected. Empty: nothing is protected. |
| `DOC_AGENT_DEMO_BANNER_TEXT` | Rewords the one-line notice shown to demo visitors; empty uses the default. |
| `DOC_AGENT_APP_PASSWORD` | Optional UI password; empty leaves the UI open. |

## Supabase

For Supabase, execute the entire [SQL setup](supabase.sql), then set
`DOC_AGENT_VECTOR_STORE=supabase`, `SUPABASE_URL`, and the server-side secret `SUPABASE_API_KEY`.
Never expose that key to the browser. The SQL uses 3072-dimensional vectors matching
`gemini-embedding-001`; see [ADR-0013](adr/0013-supabase-pgvector.md) for security and
re-indexing details. The application has no user accounts. Outside demo mode, everyone who can open it
shares the same documents and conversations.
Changing the embedding provider or model requires re-ingesting into a compatible store; do not
mix existing vectors with the new model.
