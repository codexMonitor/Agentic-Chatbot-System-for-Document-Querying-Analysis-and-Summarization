# LLM comparison figure sources

Run from the repository root in PowerShell; no API calls are made.

- `fig-llm-comparison.png`: `eval\results\llm-gemini.json`, `eval\results\llm-summary-gemini.json`, `eval\results\llm-claude.json`, `eval\results\llm-summary-claude.json`. Cost is `usage.llm_estimated_cost_usd` (chat LLM only, prices from `docs/pricing.json`); calls, retries and tokens are the `usage` totals; key facts and routing are counted from the per-question rows of the QA files. Latency is deliberately not plotted.

```powershell
python scripts\make_llm_comparison_figure.py --results 'eval\results' --out 'docs\figures\fig-llm-comparison.png'
```
