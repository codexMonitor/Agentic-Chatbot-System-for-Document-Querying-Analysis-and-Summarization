import argparse
import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any

BASELINE_PATH = Path("eval") / "results" / "baseline.json"
FINAL_PATH = Path("eval") / "results" / "final.json"
OUTPUT_PATH = Path("docs") / "results.md"
RATE_METRICS = (
    ("intent_accuracy", "Intent accuracy"),
    ("retrieval_hit_rate", "Retrieval hit rate"),
    ("key_fact_answer_rate", "Key-fact answer rate"),
    ("key_fact_context_rate", "Key-fact context rate"),
    ("invalid_citation_rate", "Invalid citation rate"),
)
OPTIONAL_RATE_METRICS = (
    ("faithfulness", "Faithfulness"),
    ("answer_relevance", "Answer relevance"),
    ("context_relevance", "Context relevance"),
)
REPRODUCED_SETTINGS = (
    ("chunk_size", "DOC_AGENT_CHUNK_SIZE"),
    ("chunk_overlap", "DOC_AGENT_CHUNK_OVERLAP"),
    ("k", "DOC_AGENT_RETRIEVAL_K"),
    ("provider", "DOC_AGENT_LLM_PROVIDER"),
    ("model", "DOC_AGENT_LLM_MODEL"),
    ("vector_store", "DOC_AGENT_VECTOR_STORE"),
)


def _read_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(result, dict):
        raise ValueError(f"{path}: result file must contain a JSON object")
    return result


def _at_path(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _display(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (str, int, float, Decimal)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _rate(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{Decimal(str(value)):.3f}"


def _latency(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{Decimal(str(value)):.0f}"


def _question_latency_median(result: Mapping[str, Any]) -> Any:
    recorded = _at_path(result, "metrics", "median_latency_ms", "per_question")
    if recorded is not None:
        return recorded
    latencies = [
        Decimal(str(row["latency_ms"]))
        for row in result.get("results", [])
        if isinstance(row, Mapping)
        and isinstance(row.get("latency_ms"), (int, float, Decimal))
        and not isinstance(row.get("latency_ms"), bool)
    ]
    return median(latencies) if latencies else None


def _node_names(*results: Mapping[str, Any]) -> list[str]:
    names = set()
    for result in results:
        for path in (
            ("metrics", "avg_latency_ms", "per_node"),
            ("metrics", "median_latency_ms", "per_node"),
        ):
            nodes = _at_path(result, *path)
            if isinstance(nodes, Mapping):
                names.update(nodes)
    return sorted(names)


def _node_latency_median(result: Mapping[str, Any], node: str) -> Any:
    return _at_path(result, "metrics", "median_latency_ms", "per_node", node)


def _table(rows: list[tuple[str, str, str]], first_column: str = "Metric") -> str:
    lines = [f"| {first_column} | Baseline | Final |", "|---|---:|---:|"]
    lines.extend(f"| {label} | {baseline} | {final} |" for label, baseline, final in rows)
    return "\n".join(lines)


def _metrics_table(baseline: Mapping[str, Any], final: Mapping[str, Any]) -> str:
    rows = []
    for key, label in RATE_METRICS:
        rows.append(
            (
                label,
                _rate(_at_path(baseline, "metrics", key)),
                _rate(_at_path(final, "metrics", key)),
            )
        )
    for key, label in OPTIONAL_RATE_METRICS:
        rows.append(
            (
                label,
                _rate(_at_path(baseline, "metrics", key)),
                _rate(_at_path(final, "metrics", key)),
            )
        )

    rows.append(
        (
            "Median latency per question (ms; from question results)",
            _latency(_question_latency_median(baseline)),
            _latency(_question_latency_median(final)),
        )
    )
    nodes = _node_names(baseline, final)
    for node in nodes:
        rows.append(
            (
                f"Median latency per node — {node} (ms)",
                _latency(_node_latency_median(baseline, node)),
                _latency(_node_latency_median(final, node)),
            )
        )

    for label, path in (
        (
            "Mean latency per question (ms; JSON aggregate)",
            ("metrics", "avg_latency_ms", "per_question"),
        ),
    ):
        rows.append(
            (label, _latency(_at_path(baseline, *path)), _latency(_at_path(final, *path)))
        )
    for node in nodes:
        path = ("metrics", "avg_latency_ms", "per_node", node)
        rows.append(
            (
                f"Mean latency per node — {node} (ms; JSON aggregate)",
                _latency(_at_path(baseline, *path)),
                _latency(_at_path(final, *path)),
            )
        )

    for label, path in (
        ("Expected LLM calls", ("counts", "llm_calls_expected")),
        ("Actual LLM calls", ("counts", "llm_calls_actual")),
        ("Input tokens", ("usage", "input_tokens")),
        ("Output tokens", ("usage", "output_tokens")),
        ("Estimated cost (USD)", ("usage", "estimated_cost_usd")),
        ("LLM-only estimated cost (USD)", ("usage", "llm_estimated_cost_usd")),
        ("Language retries", ("usage", "language_retries")),
    ):
        rows.append(
            (label, _display(_at_path(baseline, *path)), _display(_at_path(final, *path)))
        )
    return _table(rows)


def _settings_sections(
    baseline: Mapping[str, Any], final: Mapping[str, Any]
) -> tuple[str, str]:
    baseline_settings = baseline.get("settings", {})
    final_settings = final.get("settings", {})
    if not isinstance(baseline_settings, Mapping) or not isinstance(final_settings, Mapping):
        raise ValueError("result settings must be JSON objects")
    setting_names = sorted(set(baseline_settings) | set(final_settings))
    settings_rows = [
        (
            name,
            _display(baseline_settings.get(name)),
            _display(final_settings.get(name)),
        )
        for name in setting_names
    ]
    differences = [
        f"- `{name}`: `{_display(baseline_settings.get(name))}` → "
        f"`{_display(final_settings.get(name))}`"
        for name in setting_names
        if baseline_settings.get(name) != final_settings.get(name)
    ]
    return (
        _table(settings_rows, first_column="Setting"),
        "\n".join(differences) or "- No recorded settings changed.",
    )


def _powershell_quote(value: Any) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _reproduction_command(baseline: Mapping[str, Any]) -> str:
    settings = baseline.get("settings", {})
    if not isinstance(settings, Mapping):
        raise ValueError("baseline settings must be a JSON object")
    missing = [key for key, _ in REPRODUCED_SETTINGS if key not in settings]
    if missing:
        raise ValueError(
            f"baseline settings missing required reproduction fields: {', '.join(missing)}"
        )
    env_lines = [
        f"$env:{env_name} = {_powershell_quote(settings[key])}"
        for key, env_name in REPRODUCED_SETTINGS
    ]
    env_lines.extend(
        [
            '$env:DOC_AGENT_SUMMARIZE_GROUP_SIZE = "16"',
            '$env:DOC_AGENT_SUMMARIZE_SKIP_REFERENCES = "true"',
        ]
    )
    docs = settings.get("docs", r"eval\docs")
    dataset_path = r"eval\dataset.jsonl"
    output_path = r"eval\results\final.json"
    command = (
        "python -m doc_agent.eval "
        f"--dataset {_powershell_quote(dataset_path)} "
        f"--docs {_powershell_quote(docs)} "
        f"--k {settings['k']} "
        f"--chunk-size {settings['chunk_size']} "
        f"--chunk-overlap {settings['chunk_overlap']} "
        f"--out {_powershell_quote(output_path)}"
    )
    return "\n".join([*env_lines, command])


def generate_results_markdown(
    baseline: Mapping[str, Any], final: Mapping[str, Any]
) -> str:
    settings_table, differences = _settings_sections(baseline, final)
    return (
        "# Evaluation results\n\n"
        "## Baseline vs final metrics\n\n"
        f"{_metrics_table(baseline, final)}\n\n"
        "Per-question latency medians are calculated from the saved question results. "
        "Per-node medians are `n/a` unless the JSON contains median node samples; saved "
        "`avg_latency_ms` aggregates are reported separately as means.\n\n"
        "## Run settings\n\n"
        f"{settings_table}\n\n"
        "## Differences between the runs\n\n"
        f"{differences}\n\n"
        "## How to reproduce\n\n"
        "Run from the repository root in PowerShell. This command uses the repository evaluation "
        "dataset, the baseline's recorded chunk/retrieval settings, LLM provider/model, and vector "
        "store, together with the current summary defaults. The baseline JSON does not record the "
        "embedding provider/model, so their original values cannot be reproduced from that "
        "file.\n\n"
        "```powershell\n"
        f"{_reproduction_command(baseline)}\n"
        "```\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate baseline-versus-final evaluation results."
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--final", type=Path, default=FINAL_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    baseline = _read_result(args.baseline)
    final = _read_result(args.final)
    markdown = generate_results_markdown(baseline, final)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"Results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
