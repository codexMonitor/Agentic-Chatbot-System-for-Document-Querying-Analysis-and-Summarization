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
| Demo mode is left out of the host's secrets | The secrets example sets it; the [hosting guide](../hosting.md#4-check-it) says how to check that demo mode is on | The app would then accept uploads without limits. |

## Consequences

Visitors cannot try their own documents; a local run can. Deciding that a question asks for a summary
takes one or two LLM calls (a router call, plus a rewrite call in a follow-up), so a summary refused
by the limit still costs those calls. Limits kept in memory suit one process; several would each
have their own.

## Amendment, 2026-12-11: optional uploads behind the password

The Product Owner wants to let trusted visitors try their own documents.
`DOC_AGENT_DEMO_ALLOW_UPLOADS=true` now allows it; the default stays read-only.

- **A password is required.** The facade accepts an upload or deletion only when
  `DOC_AGENT_APP_PASSWORD` is set and the call carries the session of a visitor who entered it.
  Without a password the setting is ignored, with a warning in the log and the sidebar. The API has
  no sessions, so it still refuses.
- **All demo limits stay on.** An upload also counts as one request, because it spends embedding
  calls and uploaded documents can be deleted and uploaded again. Files are limited to 5 MB and the
  store to 5 uploaded documents by default.
- **Pre-loaded documents are protected** by name, ignoring letter case, using the list in
  `DOC_AGENT_DEMO_SEED_DOCUMENTS`. A list in the settings survives restarts and needs no change to
  the stored data. Its weakness is that a seeded document missing from the list counts as an upload
  and can be deleted, so `scripts/seed_demo.py` warns and prints the line to add.

Remaining risks: everyone with the password can read, replace and delete all uploaded documents. An
uploaded document may contain instructions aimed at the model, which could distort answers for other
visitors. A summary covers the whole store, so uploads raise its cost; only the summaries per day and
the summary timeout bound that.

## Amendment, 2026-12-11: shorter notice

The Product Owner replaced the long banner, which T5.9 requires, with one short line that asks
visitors not to enter private information and says that questions go to the Gemini API. When uploads
are allowed, it adds that uploaded documents are visible to everyone. `DOC_AGENT_DEMO_BANNER_TEXT`
can reword it. The page no longer says that Google may use free-tier content to improve its products,
that usage is limited, or that answers may be wrong.

## Amendment, 2026-12-11: failed uploads and unprotected documents

Uploads of PDF, DOCX and XLSX files failed on the host because `requirements.txt` still assumed a
read-only demo and left out the document readers. They are now installed, and a test compares the
file with the packages that the code imports.

- **Uploads have their own time limit**, `DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS` (240 seconds),
  because embedding a document under a provider's rate limit can take longer than a question.
- **A failed upload leaves nothing behind.** A new document is removed from the store. When a
  document was being replaced, its earlier copy stays. The visitor sees a specific reason, and the
  host's log gets one line without file content, keys or addresses.
- **The owner can protect nothing.** `DOC_AGENT_DEMO_SEED_DOCUMENTS` set to an empty value now means
  that every document can be replaced and deleted; leaving it out keeps the default protection.
  Before, an empty value also meant the default. The Product Owner wants to manage all documents,
  including the sample paper, from the app. The risk is that anyone with the password can empty the
  demo.

## Amendment, 2026-12-11: Claude answers in the hosted demo

The hosting guide and the secrets example said that no Anthropic key may be placed on the host. Claude
is billed, unlike the Gemini free tier, so a leaked key or heavy use could cost money. The Product
Owner now wants the demo to use Claude (`claude-haiku-5-5`) for answers and summaries, which needs the
key there, so that rule is reversed. The cost risk is limited by a key used only for this demo, a spend
limit set with Anthropic, and the usage limits above.

- **Embeddings stay on Gemini** (`gemini-embedding-001`): the stored vectors are tied to that model, and
  the Gemini key is still required.
- **Visitors cannot choose the model.** Demo mode offers only the provider in
  `DOC_AGENT_LLM_PROVIDER`, and the facade refuses any other. A local run still offers every provider
  that has a key.
- **The notice names both services**, replacing the text in the previous amendment.
- **Key and billing errors are hidden from visitors**, who cannot act on them; the host's log says
  which provider failed.

Remaining risk: if the key leaks, someone else can use it until the spend limit is reached or the key
is deleted.

## Amendment, 2026-12-11: changed settings reach open pages

A page that was already open kept the facade built from the settings at that time, while the page
itself read the new ones. After the owner unprotected the sample paper, such a page offered to delete
it and the facade refused. Turning demo mode on had the same gap, so an open page kept working without
limits. Each page view now compares the settings and, if they changed, uses the facade for the new
ones. That facade does not know the open conversation, so the page starts a new one, and the daily
counts start again.

## Amendment, 2026-12-11: optional choice of model

The Product Owner, so far the only user, wants to choose between Claude and Gemini in the hosted demo.
`DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH=true` now allows it; by default visitors still cannot.

- **A password is required**, as for uploads. Without one the setting is ignored, with a warning in the
  log.
- **The facade checks the choice.** It accepts another provider only from a visitor who entered the
  password, and only if that provider's key is set. Visitors still cannot name a model, because the
  model decides the price.
- **The usage limits cover both providers together**, so switching does not give more questions.
- **Gemini has its own model setting**, `DOC_AGENT_GEMINI_MODEL`. When Claude is the default,
  `DOC_AGENT_LLM_MODEL` may hold Claude's name, which Gemini would reject.
- **The notice names both services** when the choice is on, unless the owner reworded it.

Remaining risk: visitors can spend on every provider key on the host, so each one needs a spend limit.
