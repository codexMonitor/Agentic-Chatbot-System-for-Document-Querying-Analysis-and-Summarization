# Hosting the public demo

How to publish, check, change and take down the hosted demo. See the [README](../README.md) for
local setup.

This publishes a read-only demo on Streamlit Community Cloud: visitors ask about documents you loaded
beforehand. You can also [allow uploads](#optional-allow-uploads) behind a password. Claude writes the
answers and summaries; Gemini creates the embeddings. [ADR-0021](adr/0021-read-only-public-demo.md) explains the design and its risks.

## Try it locally first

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

## 1. Prepare the accounts

1. **Supabase:** create a new project used only for this demo. Its secret key gives full access, so
   never use a project that holds other data. In the SQL editor, run all of
   [docs/supabase.sql](supabase.sql). Copy the project URL and a server-side secret key.
2. **Gemini:** create an API key used only for this demo. It is always needed, because it creates the
   embeddings for documents and questions. Set a spending limit or budget alert on
   every key that has billing enabled; a project without billing cannot be charged.
3. **Anthropic:** in the Claude Console, create an API key used only for this demo, preferably in its
   own workspace, and set a spend limit. Claude answers and summarizes, so visitors spend your credit.
   To use Gemini instead, skip this and follow [Change the model](#optional-change-the-model).

## 2. Load the documents from your computer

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

## 3. Create the app

You need admin permission on the GitHub repository, and the code must be pushed.

1. On [share.streamlit.io](https://share.streamlit.io), choose **Create app** and then the option for
   an app you already have.
2. Enter the repository, the branch `main`, and the file path `streamlit_app.py`.
3. Open **Advanced settings** and select Python **3.12**.
4. Copy [.streamlit/secrets.toml.example](../.streamlit/secrets.toml.example) into **Secrets**, replace
   the placeholders, and keep `DOC_AGENT_DEMO_MODE = "true"`. Save and deploy.

The host installs [requirements.txt](../requirements.txt), which omits packages that the demo does not
use, such as Chroma.

## 4. Check it

Go through the [public demo checklist](demo.md#public-demo-checklist) on a phone before sharing
the link. An app from a public repository is public by default. To see that demo mode is on, check
that the question box says "Ask a question about the **sample** documents"; otherwise it says "your
documents".

## Optional: allow uploads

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

## Optional: change the model

Unless you [allow a choice](#optional-let-visitors-choose-the-model), the sidebar only shows the model
set in **Secrets**. To change it, edit these lines, then save and reboot the app.

| Model | `DOC_AGENT_LLM_PROVIDER` | `DOC_AGENT_LLM_MODEL` | Key |
|---|---|---|---|
| Claude | `"anthropic"` | `"claude-haiku-5-5"` | `ANTHROPIC_API_KEY` |
| Gemini | `"gemini"` | `"gemini-3.5-flash-lite"` | `GEMINI_API_KEY` |

Leave the embedding settings and `GEMINI_API_KEY` in place either way; the documents do not need to be
loaded again. With Gemini, also set `DOC_AGENT_DEMO_BANNER_TEXT`, because the default notice names
Anthropic.

## Optional: let visitors choose the model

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

## Optional: trace with LangSmith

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

## If an upload fails

The page shows the reason. For details, open the app as its owner, choose **Manage app** in the
lower-right corner, and look in the log for a line starting with `upload failed`:

```text
doc_agent.services.uploads: upload failed: error=LLMError cause=ClientError stage=embed file="paper.pdf" bytes=2215244 chunks=88
```

`error` and `cause` are exception types. The line never contains file content, keys or addresses.
`stage` shows where the upload stopped:

| Stage | What to check |
|---|---|
| `read` | The file itself, or a limit that refused it. `error=ModuleNotFoundError` means that a package is missing from [requirements.txt](../requirements.txt). |
| `chunk` | The file has no text, for example because it is a scan. |
| `embed` | The Gemini key and its quota. `error=RequestDeadlineExceeded` means the upload took longer than `DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS`. |
| `store` | Whether the Supabase project is paused, and its URL and key. |

## Good to know

- The app sleeps after 12 hours without visitors; anyone can wake it.
- Documents stay in Supabase. Conversations and the daily counts are lost whenever the app restarts.
- Supabase can pause an unused free project. The demo then shows an error until you resume it.
- The limits count questions. One question can take several LLM calls, and one summary 80 or more.
- Setting `DOC_AGENT_MAX_REQUESTS_PER_DAY = "0"` in Secrets stops all questions at once.

## Take it down or replace the keys

- **Take it down:** delete the app from its menu on share.streamlit.io, delete the demo's Gemini and
  Anthropic keys, then delete the Supabase demo project.
- **Replace a key:** create the new key, put it in the app's Secrets, reboot the app, check that it
  answers, then delete the old key. If a key has leaked, delete the old one first.
