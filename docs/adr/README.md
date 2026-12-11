# Architecture Decision Records

| ADR | Title | Status | Decision |
|---|---|---|---|
| [0000](0000-template.md) | Template | Template | Use this format for new decisions. |
| [0001](0001-langgraph.md) | Use LangGraph for orchestration | Accepted | Use a LangGraph state graph for the agent workflow. |
| [0002](0002-service-interfaces.md) | Protocol-based service interfaces and a container | Accepted | Keep nodes provider-neutral and select implementations in the container. |
| [0003](0003-scrum-adaptation.md) | Scrum adapted for a solo developer | Accepted; supervisor role pending confirmation | Adapt Scrum ceremonies and roles to a solo project. |
| [0004](0004-llm-provider.md) | LLM provider (Gemini free tier for testing) | Accepted | Use Gemini for real-provider development and testing. |
| [0005](0005-vector-store-and-embeddings.md) | Vector store and embeddings | Accepted | Separate embedding and storage interfaces and use Chroma for persistent development. |
| [0006](0006-chunking.md) | Chunking | Accepted | Split text into overlapping fixed-size character windows. |
| [0007](0007-summarization-strategy.md) | Summarization strategy | Accepted | Summarize chunks in parallel and reduce them hierarchically. |
| [0008](0008-checkpointing.md) | Checkpointing and conversation memory | Accepted | Persist conversation checkpoints in SQLite. |
| [0009](0009-nodes-may-use-error-helpers.md) | Nodes may import the provider-neutral error helpers | Accepted | Permit nodes to import shared provider-neutral errors. |
| [0010](0010-follow-up-rewriting.md) | Follow-up question rewriting | Accepted | Rewrite follow-ups using recent conversation history before routing. |
| [0011](0011-langsmith-tracing-and-studio.md) | LangSmith tracing and LangGraph Studio | Accepted | Support opt-in tracing and Studio using the same graph. |
| [0012](0012-evaluation-method.md) | Evaluation method | Accepted | Evaluate a JSONL dataset with deterministic metrics and optional LLM judging. |
| [0013](0013-supabase-pgvector.md) | Supabase pgvector | Accepted | Use server-side Supabase with RLS and exact vector search. |
| [0014](0014-chat-model-selection.md) | Per-request chat model selection | Accepted | Allow Gemini or Anthropic chat selection independently of embeddings. |
| [0015](0015-excel-csv-ingestion.md) | Read Excel and CSV tables as cited text chunks | Accepted | Convert tables to bounded chunks with headers and row references. |
| [0016](0016-summary-resilience.md) | Preserve partial summaries during provider failures | Accepted | Retry failed summary parts and preserve completed work. |
| [0017](0017-summary-defaults.md) | Use the lowest-cost rated summary settings by default | Accepted | Use group size 16 and skip reference back matter by default. |
| [0018](0018-local-fresh-clone-check.md) | Use a local source for the T5.6 fresh-clone check | Accepted for T5.6 | Verify the committed branch in a temporary local clone rather than cloning GitHub. |
| [0019](0019-offline-report-figures.md) | Generate report charts offline | Accepted for T5.10 | Generate charts from saved results; report placement and captions remain human work. |
| [0020](0020-llm-comparison-method.md) | LLM comparison method | Accepted for T5.8 | Compare chat models with fixed embeddings and refuse runs made under different conditions. |
| [0021](0021-read-only-public-demo.md) | Read-only public demo | Accepted for T5.9 | Host a demo with fixed documents (uploads optional, behind a password), private conversations and usage limits. |

Open decisions are listed in [proposed.md](proposed.md).
