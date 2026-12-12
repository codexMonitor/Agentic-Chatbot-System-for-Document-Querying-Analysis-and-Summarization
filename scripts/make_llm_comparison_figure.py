"""Draw the Gemini vs Claude comparison figure from the saved LLM comparison results, offline."""

import argparse
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from make_results import _read_result

RESULTS_DIR = Path("eval") / "results"
OUTPUT_PATH = Path("docs") / "figures" / "fig-llm-comparison.png"
PRICING_PATH = "docs/pricing.json"
# (label, QA results file, summary results file, bar color, hatch)
MODELS = (
    ("Gemini", "llm-gemini.json", "llm-summary-gemini.json", "#4477aa", None),
    ("Claude", "llm-claude.json", "llm-summary-claude.json", "#ee7733", "///"),
)
WIDTH_IN = 6.3
HEIGHT_IN = 5.6
DPI = 300
FONT_SIZE = 8


@dataclass(frozen=True)
class Usage:
    cost_usd: float
    calls: int
    retries: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int | None


@dataclass(frozen=True)
class ModelValues:
    label: str
    model: str
    qa: Usage
    summary: Usage
    key_facts_found: int
    key_facts_total: int
    routed_correctly: int
    questions: int


def _field(result: Mapping[str, Any], path: Path, *keys: str, nullable: bool = False) -> Any:
    value: Any = result
    for depth, key in enumerate(keys):
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"{path}: missing field {'.'.join(keys[: depth + 1])}")
        value = value[key]
    if value is None and not nullable:
        raise ValueError(f"{path}: field {'.'.join(keys)} is null")
    return value


def _number(value: Any, path: Path, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{path}: field {name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{path}: field {name} must be a finite nonnegative number")
    return number


def _count(value: Any, path: Path, name: str) -> int:
    number = _number(value, path, name)
    if not number.is_integer():
        raise ValueError(f"{path}: field {name} must be a whole number")
    return int(number)


def extract_usage(result: Mapping[str, Any], path: Path) -> Usage:
    def get(key: str, nullable: bool = False) -> Any:
        return _field(result, path, "usage", key, nullable=nullable)

    thinking = get("thinking_tokens", nullable=True)
    return Usage(
        cost_usd=_number(get("llm_estimated_cost_usd"), path, "usage.llm_estimated_cost_usd"),
        calls=_count(get("llm_calls"), path, "usage.llm_calls"),
        retries=_count(get("retries"), path, "usage.retries"),
        input_tokens=_count(get("input_tokens"), path, "usage.input_tokens"),
        output_tokens=_count(get("output_tokens"), path, "usage.output_tokens"),
        thinking_tokens=(
            None if thinking is None else _count(thinking, path, "usage.thinking_tokens")
        ),
    )


def extract_quality(result: Mapping[str, Any], path: Path) -> tuple[int, int, int, int]:
    """Return key facts found, key facts total, correctly routed and questions, from the rows."""
    rows = _field(result, path, "results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: field results must be a non-empty array")
    found = total = routed = 0
    for index, row in enumerate(rows):
        where = f"results[{index}]"
        if not isinstance(row, Mapping):
            raise ValueError(f"{path}: {where} must be an object")
        for key in ("intent", "expected_intent"):
            if key not in row:
                raise ValueError(f"{path}: missing field {where}.{key}")
        routed += row["intent"] == row["expected_intent"]
        facts = row.get("key_facts")
        if not facts:
            continue  # a question without key facts adds nothing to either count
        if not isinstance(facts, list):
            raise ValueError(f"{path}: field {where}.key_facts must be an array")
        missing = _field(row, path, "missing_key_facts", "answer")
        if not isinstance(missing, list):
            raise ValueError(f"{path}: field {where}.missing_key_facts.answer must be an array")
        total += len(facts)
        found += len(facts) - len(missing)
    if total == 0:
        raise ValueError(f"{path}: no result has key_facts")
    return found, total, routed, len(rows)


def extract_model(
    label: str, qa_result: Mapping[str, Any], qa_path: Path, summary: Mapping[str, Any], sp: Path
) -> ModelValues:
    model = _field(qa_result, qa_path, "settings", "model")
    found, total, routed, questions = extract_quality(qa_result, qa_path)
    return ModelValues(
        label=label,
        model=str(model),
        qa=extract_usage(qa_result, qa_path),
        summary=extract_usage(summary, sp),
        key_facts_found=found,
        key_facts_total=total,
        routed_correctly=routed,
        questions=questions,
    )


def load_values(results_dir: Path) -> list[ModelValues]:
    values = []
    for label, qa_name, summary_name, _, _ in MODELS:
        qa_path = results_dir / qa_name
        summary_path = results_dir / summary_name
        for path in (qa_path, summary_path):
            if not path.is_file():
                raise ValueError(f"missing results file: {path}")
        values.append(
            extract_model(
                label, _read_result(qa_path), qa_path, _read_result(summary_path), summary_path
            )
        )
    if values[0].questions != values[1].questions:
        raise ValueError("QA result files cover different numbers of questions")
    if values[0].key_facts_total != values[1].key_facts_total:
        raise ValueError("QA result files have different key-fact totals")
    return values


def _tokens(value: int) -> str:
    return f"{value / 1000:.1f}k" if value >= 1000 else str(value)


def _retries(count: int) -> str:
    return f"{count} retry" if count == 1 else f"{count} retries"


def _grouped(ax: Any, groups: list[str], series: list[tuple[list[float], list[str]]]) -> None:
    width = 0.38
    for (_, _, _, color, hatch), (heights, labels) in zip(MODELS, series, strict=True):
        offset = -width / 2 if hatch is None else width / 2
        positions = [index + offset for index in range(len(groups))]
        bars = ax.bar(
            positions,
            heights,
            width=width * 0.94,
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.bar_label(bars, labels=labels, padding=2, fontsize=FONT_SIZE - 1)
    ax.set_xticks(range(len(groups)), groups)
    ax.margins(y=0.22)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.4, color="#dddddd")
    ax.set_axisbelow(True)


def footnote(values: list[ModelValues]) -> str:
    claude = next(value for value in values if value.label == "Claude")
    lines = [
        f"Costs: estimated chat-LLM cost from token counts and the prices in {PRICING_PATH} "
        "(embeddings excluded).",
    ]
    silent = [
        value.label
        for value in values
        if value.qa.thinking_tokens is None and value.summary.thinking_tokens is None
    ]
    if silent:
        lines.append(f"{' and '.join(silent)} did not report thinking tokens in these runs.")
    if claude.qa.thinking_tokens is not None and claude.summary.thinking_tokens is not None:
        lines[-1] += (
            f" Claude output includes thinking (QA {_tokens(claude.qa.thinking_tokens)}, "
            f"Summary {_tokens(claude.summary.thinking_tokens)})."
        )
    lines.append("One run per model. Latency not shown: free-tier vs paid account, not comparable.")
    return "\n".join(lines)


def draw(plt: Any, values: list[ModelValues], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_IN), layout="constrained")
    (cost_ax, calls_ax), (tokens_ax, quality_ax) = axes
    questions = values[0].questions

    _grouped(
        cost_ax,
        [f"QA ({questions} questions)", "Summary"],
        [
            (
                [v.qa.cost_usd, v.summary.cost_usd],
                [f"${v.qa.cost_usd:.4f}", f"${v.summary.cost_usd:.4f}"],
            )
            for v in values
        ],
    )
    cost_ax.set_title("(a) Estimated LLM cost", fontsize=FONT_SIZE + 1)
    cost_ax.set_ylabel("USD")

    def calls_label(usage: Usage) -> str:
        return f"{usage.calls}\n({_retries(usage.retries)})"

    _grouped(
        calls_ax,
        [f"QA ({questions} questions)", "Summary"],
        [
            ([v.qa.calls, v.summary.calls], [calls_label(v.qa), calls_label(v.summary)])
            for v in values
        ],
    )
    calls_ax.set_title("(b) LLM calls (retries included)", fontsize=FONT_SIZE + 1)
    calls_ax.set_ylabel("Calls")

    def token_heights(v: ModelValues) -> list[float]:
        return [
            v.qa.input_tokens,
            v.qa.output_tokens,
            v.summary.input_tokens,
            v.summary.output_tokens,
        ]

    _grouped(
        tokens_ax,
        ["QA\ninput", "QA\noutput", "Summary\ninput", "Summary\noutput"],
        [(token_heights(v), [f"{h / 1000:.1f}" for h in token_heights(v)]) for v in values],
    )
    tokens_ax.set_title("(c) Tokens (output incl. thinking)", fontsize=FONT_SIZE + 1)
    tokens_ax.set_ylabel("Tokens (thousands)")
    tokens_ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y / 1000:.0f}"))

    total = values[0].key_facts_total
    _grouped(
        quality_ax,
        [f"Key facts in answer\n(of {total})", f"Routing correct\n(of {questions})"],
        [
            (
                [
                    100 * v.key_facts_found / v.key_facts_total,
                    100 * v.routed_correctly / v.questions,
                ],
                [f"{v.key_facts_found}/{v.key_facts_total}", f"{v.routed_correctly}/{v.questions}"],
            )
            for v in values
        ],
    )
    quality_ax.set_ylim(0, 115)
    quality_ax.set_yticks(range(0, 101, 25))
    quality_ax.set_title("(d) QA answers correct", fontsize=FONT_SIZE + 1)
    quality_ax.set_ylabel("Share correct (%)")

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, hatch=hatch, edgecolor="black", linewidth=0.6)
        for _, _, _, color, hatch in MODELS
    ]
    fig.legend(
        handles,
        [f"{v.label} ({v.model})" for v in values],
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    fig.text(0.0, 0.0, footnote(values), fontsize=FONT_SIZE - 1, ha="left", va="top")
    fig.savefig(
        out,
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"Software": "make_llm_comparison_figure.py"},
    )
    plt.close(fig)


def report(values: list[ModelValues]) -> None:
    for v in values:
        print(f"{v.label} ({v.model}):")
        for name, usage in (("QA", v.qa), ("Summary", v.summary)):
            thinking = "n/a" if usage.thinking_tokens is None else usage.thinking_tokens
            print(
                f"  {name}: cost={usage.cost_usd:.7f} USD, calls={usage.calls}, "
                f"retries={usage.retries}, input={usage.input_tokens}, "
                f"output={usage.output_tokens}, thinking={thinking}"
            )
        print(
            f"  Key facts in answer: {v.key_facts_found}/{v.key_facts_total}; "
            f"routing correct: {v.routed_correctly}/{v.questions}"
        )


def write_sources(out: Path, results_dir: Path) -> Path:
    inputs = ", ".join(
        f"`{results_dir / name}`" for _, qa, summary, _, _ in MODELS for name in (qa, summary)
    )
    command = (
        f"python scripts\\make_llm_comparison_figure.py --results '{results_dir}' --out '{out}'"
    )
    text = (
        "# LLM comparison figure sources\n\n"
        "Run from the repository root in PowerShell; no API calls are made.\n\n"
        f"- `{out.name}`: {inputs}. Cost is `usage.llm_estimated_cost_usd` (chat LLM only, "
        f"prices from `{PRICING_PATH}`); calls, retries and tokens are the `usage` totals; "
        "key facts and routing are counted from the per-question rows of the QA files. "
        "Latency is deliberately not plotted.\n\n"
        f"```powershell\n{command}\n```\n"
    )
    path = out.with_name(f"{out.stem}-sources.md")
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Draw the Gemini vs Claude comparison figure from saved JSON, offline."
    )
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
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

    try:
        values = load_values(args.results)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    plt.rcdefaults()
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": FONT_SIZE, "hatch.linewidth": 0.6}
    )
    report(values)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(plt, values, args.out)
    sources = write_sources(args.out, args.results)
    print(f"Figure written to {args.out}; sources in {sources}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
