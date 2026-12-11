# Local UI demo

## Manual checklist

- [ ] Start the UI in HTTP mode with the FastAPI server available, or in embedded mode.
- [ ] Upload a supported TXT, MD, PDF, or DOCX file. Include a filename with spaces or Vietnamese characters.
- [ ] Confirm the document appears in the sidebar and can be deleted.
- [ ] Ask a factual question and confirm sources appear below the answer in an expander.
- [ ] Ask for a summary and a structured analysis.
- [ ] Start a new conversation, then reopen the earlier conversation from the sidebar.
- [ ] Confirm the earlier messages are restored; delete a conversation and verify it disappears.

## Public demo checklist

For the hosted demo ([setup](../README.md#hosting)). Uploads are off unless you
[allow them](../README.md#optional-allow-uploads), so present the preloaded paper. Do this from a phone as well as a computer.

- [ ] A short privacy notice under the title names the Anthropic and Gemini APIs.
- [ ] The question box says "Ask a question about the **sample** documents". **If it says "your
  documents", demo mode is off: take the app down.**
- [ ] The sidebar lists only the sample documents, with no upload or delete controls.
- [ ] If uploads are allowed: the password is asked first; protected documents have no delete
  button; a small PDF can be uploaded, asked about and deleted.
- [ ] If `DOC_AGENT_DEMO_SEED_DOCUMENTS` is set to `""`: every document has a delete button,
  including the sample paper. Deleting the last one shows a prompt to upload a document.
- [ ] The sidebar shows `anthropic / claude-haiku-5-5` under Model, with no way to change it. (Or the
  Gemini model, if you [configured that](../README.md#optional-change-the-model).)
- [ ] If `DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH` is `"true"`: instead, after the password, a selector
  under Model starts on Claude and also offers `gemini / gemini-3.5-flash-lite`. Ask one question
  with each; the line under each answer names its model.
- [ ] The **Details** under an answer show a cost.
- [ ] A question gets an answer with sources.
- [ ] Open the app in a private window. It shows no conversations from the first window.
- [ ] In the first window, start a new conversation and reopen the earlier one.
- [ ] **LangSmith tracing is off** (`LANGSMITH_TRACING = "false"` in Secrets) before the URL is shared.
  While it is on, questions, retrieved passages and the text of uploaded documents are sent to
  LangSmith, and API keys are the only thing masked. If you are the only user and
  [turned it on](../README.md#optional-trace-with-langsmith) (`LANGSMITH_TRACING = "true"`,
  `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT = "doc-agent"`, plus `LANGSMITH_ENDPOINT` if your account
  needs one), a question appears in the `doc-agent` project.
- [ ] A summary works. Each one uses part of the daily allowance, so try only one.

Open the app a few minutes before presenting: it sleeps after 12 hours without visitors.

## Five-minute demo script

For a local run, where documents can be uploaded.

1. **0:00–0:45 — Start.** Open the local app.
2. **0:45–1:30 — Upload.** Upload a document with a filename containing spaces or Vietnamese characters. Show it in the document list.
3. **1:30–2:15 — Ask and show sources.** Ask a question answered by the document, then open the Sources expander and identify the source file and chunk.
4. **2:15–3:00 — Summarize.** Ask “Summarize the document” and note that a long summary can take several minutes.
5. **3:00–3:45 — Analyze.** Ask for a comparison or structured analysis and show the result.
6. **3:45–5:00 — Reopen history.** Start another conversation, return to the first conversation from the sidebar, show that its messages were restored, and point out the title/date and delete action.
