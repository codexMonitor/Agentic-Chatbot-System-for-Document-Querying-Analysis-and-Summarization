# Evaluation results

## Baseline vs final metrics

| Metric | Baseline | Final |
|---|---:|---:|
| Intent accuracy | 0.857 | 0.857 |
| Retrieval hit rate | 1.000 | 1.000 |
| Key-fact answer rate | n/a | 0.936 |
| Key-fact context rate | n/a | 0.962 |
| Invalid citation rate | 0.000 | 0.000 |
| Faithfulness | n/a | n/a |
| Answer relevance | n/a | n/a |
| Context relevance | n/a | n/a |
| Median latency per question (ms; from question results) | 3728 | 5633 |
| Median latency per node — analysis (ms) | n/a | n/a |
| Median latency per node — qa (ms) | n/a | n/a |
| Median latency per node — rewrite (ms) | n/a | n/a |
| Median latency per node — router (ms) | n/a | n/a |
| Mean latency per question (ms; JSON aggregate) | 9046 | 11917 |
| Mean latency per node — analysis (ms; JSON aggregate) | 2315 | 7446 |
| Mean latency per node — qa (ms; JSON aggregate) | 7899 | 10922 |
| Mean latency per node — rewrite (ms; JSON aggregate) | 0 | 0 |
| Mean latency per node — router (ms; JSON aggregate) | 2311 | 1728 |
| Expected LLM calls | 28 | 28 |
| Actual LLM calls | 28 | 29 |
| Input tokens | n/a | 16517 |
| Output tokens | n/a | 2383 |
| Estimated cost (USD) | n/a | n/a |
| LLM-only estimated cost (USD) | n/a | 0.0109126 |
| Language retries | n/a | 0 |

Per-question latency medians are calculated from the saved question results. Per-node medians are `n/a` unless the JSON contains median node samples; saved `avg_latency_ms` aggregates are reported separately as means.

## Run settings

| Setting | Baseline | Final |
|---|---:|---:|
| chunk_overlap | 50 | 50 |
| chunk_size | 500 | 500 |
| docs | eval\docs | eval\docs |
| k | 4 | 4 |
| min_chunk_chars | n/a | 0 |
| model | gemini-3.5-flash-lite | gemini-3.5-flash-lite |
| provider | gemini | gemini |
| summarize_chunk_size | n/a | 500 |
| summarize_group_size | n/a | 16 |
| summarize_retry_pause_s | n/a | 20.0 |
| summarize_sample_ratio | n/a | 1.0 |
| summarize_skip_references | n/a | true |
| summarize_workers | n/a | 2 |
| vector_store | chroma | chroma |

## Differences between the runs

- `min_chunk_chars`: `n/a` → `0`
- `summarize_chunk_size`: `n/a` → `500`
- `summarize_group_size`: `n/a` → `16`
- `summarize_retry_pause_s`: `n/a` → `20.0`
- `summarize_sample_ratio`: `n/a` → `1.0`
- `summarize_skip_references`: `n/a` → `true`
- `summarize_workers`: `n/a` → `2`

## How to reproduce

Run from the repository root in PowerShell. This command uses the repository evaluation dataset, the baseline's recorded chunk/retrieval settings, LLM provider/model, and vector store, together with the current summary defaults. The baseline JSON does not record the embedding provider/model, so their original values cannot be reproduced from that file.

```powershell
$env:DOC_AGENT_CHUNK_SIZE = '500'
$env:DOC_AGENT_CHUNK_OVERLAP = '50'
$env:DOC_AGENT_RETRIEVAL_K = '4'
$env:DOC_AGENT_LLM_PROVIDER = 'gemini'
$env:DOC_AGENT_LLM_MODEL = 'gemini-3.5-flash-lite'
$env:DOC_AGENT_VECTOR_STORE = 'chroma'
$env:DOC_AGENT_SUMMARIZE_GROUP_SIZE = "16"
$env:DOC_AGENT_SUMMARIZE_SKIP_REFERENCES = "true"
python -m doc_agent.eval --dataset 'eval\dataset.jsonl' --docs 'eval\docs' --k 4 --chunk-size 500 --chunk-overlap 50 --out 'eval\results\final.json'
```
