# Evaluation and LLM comparison

How to rerun the recorded evaluation, regenerate the report figures and compare chat models.
These steps are moved from the [README](../README.md).

## Evaluation

The recorded final run uses the following command and the real Gemini/Chroma settings described in
[results](results.md). It makes real provider calls, consuming quota or money. Download PDF
version v1 of [arXiv 2611.13436](https://arxiv.org/abs/2611.13436) and save it as
`eval\docs\2611.13436v1.pdf`. This third-party PDF is intentionally untracked and `eval\docs` is
git-ignored; the workbook `eval\docs\sample_financial_report.xlsx` is tracked. The required `--docs`
argument has no default. The runner ingests all supported files in the specified directory,
including the workbook. If the PDF is missing, the runner does not check for it and continues, so
the results do not evaluate the intended paper. It errors if the directory does not exist or has
no supported documents. Summaries are skipped by default. Review the reference answers as described
in [the evaluation notes](../eval/README.md).

```powershell
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --out eval\results\final.json
python scripts\make_results.py
```

The first command overwrites the saved final results; the second regenerates
[docs/results.md](results.md) from the saved baseline and final JSON files. See that report
for the full reproduction settings and metric caveats. Optional `--judge` evaluation requires
`pip install -e ".[eval]"` and additional real Gemini calls.

For offline report charts, install `pip install -e ".[figures]"` and run
`python scripts\make_figures.py`. The figures and their input provenance are written to
`docs\figures`; missing baseline metrics remain unavailable.
`python scripts\make_llm_comparison_figure.py` draws the Gemini vs Claude comparison
(cost, calls, tokens, key facts) from the four saved `eval\results\llm-*.json` files into
`docs\figures\fig-llm-comparison.png`, with its sources next to it; it stops with the name of
any missing field instead of guessing.

## Running the LLM comparison

Compare chat models on the same questions and documents. These commands make real provider calls.
`--provider` and `--model` change only the chat LLM, so the embedding settings stay the same for
every run. Set `GEMINI_API_KEY` and `ANTHROPIC_API_KEY` first; a provider without a key is rejected
before any call is made.

Use a separate, empty store so that documents uploaded in the UI are not retrieved, and run both
models on the same commit with no uncommitted changes:

```powershell
$env:DOC_AGENT_EMBEDDING_PROVIDER = "gemini"
$env:DOC_AGENT_EMBEDDING_MODEL = "gemini-embedding-001"
$env:DOC_AGENT_VECTOR_STORE = "chroma"
$env:DOC_AGENT_PERSIST_DIR = ".doc_agent_data\llm-comparison"
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --provider gemini --model gemini-3.5-flash-lite --out eval\results\llm-gemini.json
python -m doc_agent.eval --dataset eval\dataset.jsonl --docs eval\docs --k 4 --chunk-size 500 --chunk-overlap 50 --provider anthropic --model claude-haiku-5-5 --out eval\results\llm-claude.json
python scripts\compare_llms.py eval\results\llm-gemini.json eval\results\llm-claude.json
```

The last command is offline and writes `docs\llm-comparison.md`. It refuses runs whose dataset,
documents, chunk size, `k`, embedding model or commit differ, unless `--allow-mismatch` is given.

- Without `--out`, each run is saved as `eval\results\<UTC-timestamp>-<provider>-<model>.json`.
- `--ids 02,14` runs only those questions. Summaries still need `--include-summarize`.
- `--summary <file> <file>` adds a section comparing summarization runs.

Costs in the report are estimates for the chat LLM only. Claude's output tokens include its
thinking; Gemini's thinking tokens are counted separately, so the report shows a second cost that
adds them where Gemini reports them. See
[ADR-0020](adr/0020-llm-comparison-method.md) for the method and its limits.
