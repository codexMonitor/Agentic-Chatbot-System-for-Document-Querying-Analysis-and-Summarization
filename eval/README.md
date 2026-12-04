# Evaluation dataset

`dataset.jsonl` contains the 15 rows from `seed_questions.md`, converted to the runner's JSONL
schema. The reference answers are copied from the seed file; no additional answers were drafted.

**Human review required:** verify every `reference_answer` against the source PDF before using the
dataset for evaluation. The seed file itself notes that its answers were drafted from pages 1–10
and need checking. Add any additional questions or answers only after the human supplies them.

The `source_docs` entries use the PDF basename expected from ingestion. Download PDF version v1 of
[arXiv 2611.13436](https://arxiv.org/abs/2611.13436) and save it as
`eval\docs\2611.13436v1.pdf` for the documented run command. This third-party PDF is intentionally
untracked and `eval\docs` is git-ignored. The runner requires `--docs` and has no default document
directory. It ingests all supported files there, including the tracked
`eval\docs\sample_financial_report.xlsx`. If the PDF is missing, the runner does not check for it
and continues, so the results do not evaluate the intended paper. It errors if the directory does
not exist or has no supported documents. No pytest test is skipped because this PDF is missing;
`tests\test_ui.py::test_embedded_ui_starts_with_fake_services` is skipped if `streamlit.testing.v1`
is unavailable. Questions marked with `expected_intent: "summarize"` remain in the dataset but are
skipped by default because summarization can be expensive.

`dataset_excel.jsonl` is a separate three-question review set built from the generated
`docs\sample_financial_report.xlsx` workbook. It is intentionally not merged into the PDF dataset.
Verify its reference answers against that sample workbook before using it for evaluation.

Install the optional judge dependency with `pip install -e ".[eval]"`. `--judge` uses the Ragas
collections API and a configured real Gemini model; otherwise the judged metrics remain `null`.
