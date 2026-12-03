# Model pricing

The evaluation runner reads rates from [`pricing.json`](pricing.json). `null` values mean
**TBD**, not free. Fill in the current numeric USD rates per one million tokens in that JSON
before interpreting estimated costs; update the matching source URL and date at the same time.
Do not treat estimates as invoices. LLM costs require both input and output rates; embedding costs
use the input rate only. If a required rate or token count is missing/TBD, total
`estimated_cost_usd` is `null` and the runner logs a warning. `llm_estimated_cost_usd` covers LLM
calls only, so it stays numeric when embedding tokens are not reported.

| Provider | Model | Input USD / 1M tokens | Output USD / 1M tokens | Source URL | Date checked |
|---|---|---:|---:|---|---|
| Gemini | `gemini-3.5-flash-lite` | 0.30 | 2.50 | [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) | 2026-12-02 |
| Gemini (embedding) | `gemini-embedding-001` | 0.15 | 0.00 | [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) | 2026-12-02 |
| Anthropic | `claude-haiku-5-5` | 0.10 | 0.50 | [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing) | 2026-12-02 |

Prices are intentionally left TBD because no prices were supplied for this study. The run cost
includes LLM and embedding costs when rates and reported tokens are available; embedding request
counts and input tokens are also tracked separately. Embedding estimates use the input rate only.
