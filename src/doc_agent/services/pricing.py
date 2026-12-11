import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_PRICING_FILE = Path(__file__).resolve().parents[3] / "docs" / "pricing.json"


def _load_prices(path: Path = _PRICING_FILE) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of model price entries")
    prices = {}
    for row in data:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("provider"), str)
            or not isinstance(row.get("model"), str)
        ):
            raise ValueError(f"{path}: each price entry needs provider and model strings")
        prices[(row["provider"], row["model"])] = row
    return prices


def attach_costs(
    usage: dict[str, Any],
    provider: str,
    model: str,
    *,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
    pricing_path: Path = _PRICING_FILE,
) -> dict[str, Any]:
    """Return a usage copy with per-node and run cost estimates, or null when unavailable."""
    result = {
        **usage,
        "per_node": {name: dict(values) for name, values in usage.get("per_node", {}).items()},
    }
    entry = _load_prices(pricing_path).get((provider, model))
    rates = None
    if entry is not None:
        input_rate = entry.get("input_usd_per_million")
        output_rate = entry.get("output_usd_per_million")
        if _valid_rate(input_rate) and _valid_rate(output_rate):
            rates = (float(input_rate), float(output_rate))
    if rates is None and usage.get("llm_calls", 0):
        logger.warning(
            "No complete pricing entry for provider=%s model=%s; estimated_cost_usd is null.",
            provider,
            model,
        )
    for values in result["per_node"].values():
        values["estimated_cost_usd"] = _cost(values, rates)
    node_costs = [values["estimated_cost_usd"] for values in result["per_node"].values()]
    if not usage.get("llm_calls", 0):
        llm_cost = 0.0
    elif node_costs and all(cost is not None for cost in node_costs):
        llm_cost = sum(node_costs)
    else:
        llm_cost = None
    embedding_cost = 0.0
    if usage.get("embedding_calls", 0):
        embedding_entry = (
            _load_prices(pricing_path).get((embedding_provider, embedding_model))
            if embedding_provider is not None and embedding_model is not None
            else None
        )
        input_rate = embedding_entry.get("input_usd_per_million") if embedding_entry else None
        if not _valid_rate(input_rate):
            logger.warning(
                "No embedding input price for provider=%s model=%s; estimated_cost_usd is null.",
                embedding_provider,
                embedding_model,
            )
            embedding_cost = None
        elif usage.get("embedding_input_tokens") is None:
            embedding_cost = None
        else:
            embedding_cost = usage["embedding_input_tokens"] * float(input_rate) / 1_000_000
    result["embedding_estimated_cost_usd"] = embedding_cost
    result["llm_estimated_cost_usd"] = llm_cost
    result["llm_estimated_cost_with_thinking_usd"] = _cost_with_thinking(
        provider, llm_cost, usage.get("thinking_tokens"), rates
    )
    result["estimated_cost_usd"] = (
        llm_cost + embedding_cost if llm_cost is not None and embedding_cost is not None else None
    )
    return result


def _cost(usage: dict[str, Any], rates: tuple[float, float] | None) -> float | None:
    if rates is None:
        return None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * rates[0] + output_tokens * rates[1]) / 1_000_000


def _cost_with_thinking(
    provider: str,
    llm_cost: float | None,
    thinking_tokens: int | None,
    rates: tuple[float, float] | None,
) -> float | None:
    """LLM cost including thinking; null when the provider's thinking tokens are unknown."""
    if provider == "anthropic":
        return llm_cost  # Anthropic's output_tokens already include thinking.
    if provider != "gemini" or llm_cost is None or thinking_tokens is None or rates is None:
        return None
    return llm_cost + thinking_tokens * rates[1] / 1_000_000


def _valid_rate(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )
