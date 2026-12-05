# Figure sources

Run from the repository root in PowerShell; no API calls are made.

- `fig-eval-baseline-vs-final.png`: `eval\results\baseline.json`, `eval\results\final.json`; baseline key-fact rates only: `eval\results\baseline.rescored.json` (re-scored with key facts). Missing rates are marked n/a.
- `fig-latency-per-node.png`: `eval\results\baseline.json`, `eval\results\final.json`. Values are recorded per-node means, not medians.
- `fig-cost-study.png`: `eval\results\cost-baseline.json`, `eval\results\cost-group16.json`, `eval\results\cost-chunk800.json`, `eval\results\cost-min450.json`, `eval\results\cost-sample50.json`, `eval\results\cost-group16-v2.json`, `eval\results\cost-group16-noref.json`. Costs are LLM-only estimates; quality ratings and tokens are not shown.

```powershell
python scripts\make_figures.py --out 'docs\figures' --baseline 'eval\results\baseline.json' --final 'eval\results\final.json'
```
