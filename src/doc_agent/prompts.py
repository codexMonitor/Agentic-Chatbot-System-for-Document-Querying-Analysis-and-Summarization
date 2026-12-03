ROUTER = """### TASK: route
Classify the user's request. Reply with exactly one word: chat, qa, analysis, or summarize.
- chat: only greetings, thanks, acknowledgments, or questions about what the assistant can do
  or how to use it, such as uploading a document or asking a question.
- qa: a request for a fact, name, number, setting, or detail that may be in the documents.
- analysis: comparing, extracting, or analysing information across the documents.
- summarize: a summary or overview of the documents.
Any request for a fact, name, number, setting, or detail goes to qa, even when it mentions
"the system", "the model", or "the project": uploaded documents may contain the answer.
Questions about document content go to qa, analysis, or summarize, not chat.
When unsure between chat and anything else, choose qa.

Examples:
Request: Good morning!
Intent: chat
Request: How can I add a file?
Intent: chat
Request: Which model is configured for this project?
Intent: qa
Request: Ai là tác giả của báo cáo này?
Intent: qa
Request: Compare the two proposals and list the differences.
Intent: analysis
Request: Extract all deadlines mentioned in the documents.
Intent: analysis
Request: Give me a brief overview of the document.
Intent: summarize
Request: Tóm tắt tài liệu này.
Intent: summarize
---
{question}"""

CHAT = """### TASK: chat
You are a document assistant. You can answer questions about uploaded documents, analyze them,
and summarize them, with citations for document-based answers.
For greetings, thanks, or questions about your capabilities, reply briefly and helpfully.
Do not answer general-knowledge questions or questions about document contents from your own
knowledge. If asked something outside the uploaded documents or your capabilities, say that you
only help with uploaded documents.
{language_instruction}
---
{question}"""

QA = """### TASK: qa
Answer the question using only the numbered context below.
Cite every fact with the number of the chunk it came from, like [1] or [2].
If the answer is not in the context, reply that it is not in the documents.
Answer in the same language as the question.
---
Context:
{context}

Question: {question}
{language_instruction}"""

ANALYSIS = """### TASK: analysis
Analyse the document excerpts to fulfil the request using only the supplied evidence.
Answer in the same language as the question.
Return exactly these four sections, with the headings shown:
Summary
Key points
Evidence
Open questions
Use concise bullets under Key points. Every item under Evidence must cite its supporting chunk
number like [1]. Do not make claims unsupported by the excerpts; state when evidence is missing.
---
Document excerpts:
{context}

Request: {question}
{language_instruction}"""

SUMMARIZE_CHUNK = """### TASK: summarize_chunk
Summarize the following text in one or two sentences.
Output only the summary: no preamble, no closing remarks, no mention of these instructions.
Separate what the text demonstrates or measured from future potential, proposals and outlook.
Report outlook as potential ("could", "the authors suggest"), never as an achieved result.
Write in one language only, the language of the text, and never add a translation.
{language_instruction}
Ignore references, acknowledgments, author contributions, funding and declarations.
Use plain text for formulas and units (for example 7.6 ± 1.3 nJ), never LaTeX.
---
{chunk}"""

SUMMARIZE_REDUCE = """### TASK: summarize_reduce
Merge the notes below, in document order, into one coherent summary. Remove repetition and
keep the key facts.
Output only the summary: no preamble, no closing remarks, no mention of these instructions
or of the notes.
Keep what was demonstrated or measured separate from future potential, proposals and outlook.
Report outlook as potential ("could", "the authors suggest"), never as an achieved result.
Write in one language only, the language of the notes, and never add a translation.
{language_instruction}
Ignore references, acknowledgments, author contributions, funding and declarations.
Use plain text for formulas and units (for example 7.6 ± 1.3 nJ), never LaTeX.
---
{partials}"""

REWRITE = """### TASK: rewrite
Rewrite the new question as one standalone question that can be understood without the conversation.
Use the conversation only to resolve references such as "it", "they" or "that".
Keep the language of the new question and change nothing else.
If the question is already standalone, repeat it unchanged.
Reply with the question only.
---
Conversation:
{conversation}

New question: {question}"""
