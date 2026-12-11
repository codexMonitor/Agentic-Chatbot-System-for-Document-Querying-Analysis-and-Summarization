# ADR-0021: Read-only public demo

- **Status:** Accepted for T5.9
- **Date:** 2026-12-11

## Context

T5.9 describes a hosted demo in which all visitors share one document space and can upload to it.
Anyone with the link could then publish private or unsuitable files to every other visitor, delete
documents, and spend provider quota on embeddings. ADR-0013 also says that the application must not
be publicly exposed, because its Supabase key bypasses row-level security. The Product Owner decided
on 2026-12-11 to host a read-only demo instead.

## Decision

With `DOC_AGENT_DEMO_MODE=true`:

- **Documents are read-only.** The facade refuses uploads and deletions. Documents are loaded
  beforehand, from a developer machine, with `scripts/seed_demo.py`.
- **Conversations are private to a browser session.** The facade records which session started each
  conversation and refuses any other. Listing all conversations is refused.
- **Usage is limited** per session, per day, for summaries, for simultaneous requests and for
  question length. The facade checks every request. The container also passes the limiter to the
  summarize node, which checks it before its first LLM call.
- **The API serves no conversations.** It has no sessions, so in demo mode it refuses chat, uploads,
  deletions and conversation lists with status 403.

The limiter and facade are shared by the whole process from a module, not from
`st.cache_resource`: any visitor's browser can ask Streamlit to clear that cache, which would reset
the limits.

This narrows the statement in ADR-0013: the demo may be public, but only with a Supabase project
that holds nothing except the demo's public documents.

## Threat model

| Threat | Protection | What remains |
|---|---|---|
| A visitor uses up the quota or runs up cost | Usage limits; provider spending limits; a key used only here | A new tab is a new session, so one person can use the whole daily allowance. The daily limits restart with the app. |
| A visitor enters private data | Banner; private conversations; LangSmith tracing off; only error types are logged for failed requests | Questions still reach Gemini and stay in the host's SQLite file until it restarts. |
| A visitor reads another's conversation | Random conversation ids tied to a session and checked in the facade | A session is not a login: someone using the same open tab sees its conversations. |
| A visitor changes the shared documents | Uploads and deletions refused in the facade | None through the app. |
| The Supabase secret key leaks from the host | Dedicated project with public documents only; key never sent to the browser | The key has full access to that project. Rotate it and seed again. |
| Instructions hidden in a question or document | Only vetted documents; the model has no tools | Answers can be wrong or off-topic. |
| Demo mode is left out of the host's secrets | The secrets example sets it; the README says to check for the banner | The app would then accept uploads without limits. |

## Consequences

Visitors cannot try their own documents; a local run can. Deciding that a question asks for a summary
takes one or two LLM calls (a router call, plus a rewrite call in a follow-up), so a summary refused
by the limit still costs those calls. Limits kept in memory suit one process; several would each
have their own.
