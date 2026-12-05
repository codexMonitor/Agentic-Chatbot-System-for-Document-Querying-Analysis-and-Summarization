import argparse
import math
import sys
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any

from make_results import BASELINE_PATH, FINAL_PATH, _at_path, _read_result

OUTPUT_PATH = Path("docs") / "figures"
EXPERIMENTS = (
    ("Baseline", "cost-baseline.json"),
    ("Group 16", "cost-group16.json"),
    ("Chunk 800", "cost-chunk800.json"),
    ("Min 450", "cost-min450.json"),
    ("Sample 50%", "cost-sample50.json"),
    ("Group 16 v2", "cost-group16-v2.json"),
    ("Group 16 v2\nno refs", "cost-group16-noref.json"),
)
RESULTS_DIR = Path("eval") / "results"
METRICS = (
    ("intent_accuracy", "Intent"),
    ("retrieval_hit_rate", "Retrieval"),
    ("key_fact_answer_rate", "Key facts\nanswer"),
    ("key_fact_context_rate", "Key facts\ncontext"),
)


def _number(value: Any, description: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{description}: expected a number or null")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{description}: expected a finite nonnegative number")
    return number


def _save(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=200, metadata={"Software": "make_figures.py"})


def _metric_chart(
    plt: Any,
    baseline: Mapping[str, Any],
    rescored: Mapping[str, Any],
    final: Mapping[str, Any],
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for offset, label, result, color in (
        (-0.19, "Baseline", baseline, "#4477aa"),
        (0.19, "Final", final, "#ee7733"),
    ):
        first = True
        for index, (key, _) in enumerate(METRICS):
            is_rescored = label == "Baseline" and key in (
                "key_fact_answer_rate",
                "key_fact_context_rate",
            )
            source = rescored if is_rescored else result
            value = _number(_at_path(source, "metrics", key), f"{label} {key}")
            if value is not None and value > 1:
                raise ValueError(f"{label} {key}: rate exceeds 1")
            position = index + offset
            if value is None:
                ax.text(position, 0.02, "n/a", ha="center", va="bottom", fontsize=9, rotation=90)
            else:
                bars = ax.bar(
                    position,
                    value,
                    width=0.36,
                    color=color,
                    label=label if first else None,
                    hatch="//" if is_rescored else None,
                    edgecolor="black" if is_rescored else None,
                )
                first = False
                ax.bar_label(bars, labels=[f"{value:.3f}"], padding=2, fontsize=9)
            print(f"  {label} {key}: {value:.3f}" if value is not None else f"  {label} {key}: n/a")
    ax.set_xticks(range(len(METRICS)), [label for _, label in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    fig.suptitle("Evaluation: baseline vs final")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    ax.set_xlabel("Hatched: baseline re-scored with key facts", fontsize=8, labelpad=8)
    _save(fig, out)
    plt.close(fig)


def _node_values(result: Mapping[str, Any], label: str) -> dict[str, float]:
    values = _at_path(result, "metrics", "avg_latency_ms", "per_node")
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError(f"{label} per-node latency must be an object")
    nodes = {}
    for name, value in values.items():
        number = _number(value, f"{label} latency {name}")
        if number is not None:
            nodes[name] = number
    return nodes


def _latency_note(result: Mapping[str, Any]) -> str:
    note = "Mean over a single run on the Gemini free tier"
    rows = result.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Final results must be an array")
    timings = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Final result must be an object")
        value = _number(row.get("latency_ms"), "Final question latency")
        if value is not None:
            timings.append((row.get("id"), value))
    if timings:
        midpoint = median(value for _, value in timings)
        outliers = [(question_id, value) for question_id, value in timings if value > 5 * midpoint]
        if outliers:
            descriptions = []
            for question_id, value in outliers:
                if not isinstance(question_id, str) or not question_id:
                    raise ValueError("Final outlier must have a question ID")
                label = question_id if question_id.startswith("Q") else f"Q{question_id}"
                descriptions.append(f"{label}, {value / 1000:.0f} s")
            count = "one outlier" if len(outliers) == 1 else f"{len(outliers)} outliers"
            note += f"; includes {count} ({'; '.join(descriptions)})"
    return note


def _latency_chart(
    plt: Any, baseline: Mapping[str, Any], final: Mapping[str, Any], out: Path
) -> None:
    baseline_nodes = _node_values(baseline, "Baseline")
    final_nodes = _node_values(final, "Final")
    if not baseline_nodes:
        print("  Baseline per-node latency unavailable; plotting final only.")
    if not final_nodes:
        print("  Final per-node latency unavailable.")
    nodes = sorted(set(baseline_nodes) | set(final_nodes))
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for label, values, color, offset in (
        ("Baseline", baseline_nodes, "#4477aa", -0.19 if baseline_nodes else 0),
        ("Final", final_nodes, "#ee7733", 0.19 if baseline_nodes else 0),
    ):
        if not values:
            continue
        first = True
        for index, node in enumerate(nodes):
            value = values.get(node)
            if value is None:
                ax.text(
                    index + offset,
                    0.02,
                    "n/a",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=9,
                    rotation=90,
                )
                print(f"  {label} {node}: n/a")
            else:
                ax.bar(
                    index + offset, value, width=0.36, color=color, label=label if first else None
                )
                first = False
                print(f"  {label} {node}: {value:.2f} ms")
    if not nodes:
        ax.text(0.5, 0.5, "Per-node latency unavailable", transform=ax.transAxes, ha="center")
    else:
        ax.legend()
    ax.set_xticks(range(len(nodes)), nodes)
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Average latency per node")
    ax.text(0.5, -0.14, _latency_note(final), transform=ax.transAxes, ha="center", fontsize=8)
    _save(fig, out)
    plt.close(fig)


def _llm_cost(result: Mapping[str, Any], path: Path) -> tuple[float | None, str]:
    direct = _at_path(result, "usage", "llm_estimated_cost_usd")
    if direct is not None:
        return _number(direct, f"{path} LLM cost"), "llm_estimated_cost_usd"
    nodes = _at_path(result, "usage", "per_node")
    if not isinstance(nodes, Mapping) or not nodes:
        return None, "unavailable (no per-node costs)"
    costs = []
    for name, node in nodes.items():
        if not isinstance(node, Mapping):
            raise ValueError(f"{path}: usage.per_node.{name} must be an object")
        cost = _number(node.get("estimated_cost_usd"), f"{path} {name} cost")
        if cost is None:
            return None, "unavailable (incomplete per-node costs)"
        costs.append(cost)
    return sum(costs), "sum of per-node estimated_cost_usd"


def _cost_chart(plt: Any, out: Path) -> list[Path]:
    records = []
    for label, filename in EXPERIMENTS:
        path = RESULTS_DIR / filename
        if "FAILED" in filename.upper() or not path.is_file():
            print(f"  Skipping optional cost input: {path}")
            continue
        result = _read_result(path)
        calls = _number(_at_path(result, "counts", "llm_calls_actual"), f"{path} calls")
        cost, source = _llm_cost(result, path)
        print(
            f"  {path}: calls={calls if calls is not None else 'n/a'}, "
            f"LLM cost={f'{cost:.7f}' if cost is not None else 'n/a'} USD ({source})"
        )
        records.append((label, path, calls, cost))

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 5.2), layout="constrained")
    for ax, title, index, color in (
        (axes[0], "LLM calls", 2, "#4477aa"),
        (axes[1], "Estimated LLM cost (USD)", 3, "#ee7733"),
    ):
        for position, record in enumerate(records):
            value = record[index]
            if value is None:
                ax.text(
                    position,
                    0.02,
                    "n/a",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=9,
                    rotation=90,
                )
            else:
                ax.bar(position, value, color=color)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(
            range(len(records)), [record[0] for record in records], rotation=50, ha="right"
        )
        ax.tick_params(axis="x", labelsize=11)
        if not records:
            ax.text(0.5, 0.5, "No inputs", transform=ax.transAxes, ha="center")
    fig.suptitle("Cost study: observed calls and LLM estimates")
    _save(fig, out)
    plt.close(fig)
    return [record[1] for record in records]


def _quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _sources(out: Path, baseline: Path, rescored: Path, final: Path, costs: list[Path]) -> None:
    command = (
        "python scripts\\make_figures.py "
        f"--out {_quote(out)} --baseline {_quote(baseline)} --final {_quote(final)}"
    )
    inputs = ", ".join(f"`{path}`" for path in costs) if costs else "None available"
    text = (
        "# Figure sources\n\n"
        "Run from the repository root in PowerShell; no API calls are made.\n\n"
        f"- `fig-eval-baseline-vs-final.png`: `{baseline}`, `{final}`; "
        f"baseline key-fact rates only: `{rescored}` (re-scored with key facts). "
        "Missing rates are marked n/a.\n"
        f"- `fig-latency-per-node.png`: `{baseline}`, `{final}`. "
        "Values are recorded per-node means, not medians.\n"
        f"- `fig-cost-study.png`: {inputs}. Costs are LLM-only estimates; "
        "quality ratings and tokens are not shown.\n\n"
        f"```powershell\n{command}\n```\n"
    )
    (out / "figures-sources.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate report figures from saved JSON, offline."
    )
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--final", type=Path, default=FINAL_PATH)
    args = parser.parse_args(argv)
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print('matplotlib is required; run pip install -e ".[figures]"', file=sys.stderr)
        return 1
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    baseline = _read_result(args.baseline)
    rescored_path = args.baseline.with_name(f"{args.baseline.stem}.rescored{args.baseline.suffix}")
    if rescored_path.is_file():
        rescored = _read_result(rescored_path)
    else:
        print(f"Rescored baseline unavailable: {rescored_path}; key-fact rates marked n/a.")
        rescored = {}
    final = _read_result(args.final)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation inputs: {args.baseline}, {args.final}")
    _metric_chart(plt, baseline, rescored, final, args.out / "fig-eval-baseline-vs-final.png")
    print("Per-node mean latency:")
    _latency_chart(plt, baseline, final, args.out / "fig-latency-per-node.png")
    print("Cost study:")
    costs = _cost_chart(plt, args.out / "fig-cost-study.png")
    _sources(args.out, args.baseline, rescored_path, args.final, costs)
    print(f"Figures and sources written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
