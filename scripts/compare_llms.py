"""Compare saved evaluation runs of different chat models (offline: reads JSON, writes Markdown)."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

DEFAULT_OUT = Path("docs") / "llm-comparison.md"
UNAVAILABLE = "The language model is unavailable. Please try again."
# A run that does not record one of these cannot be shown to be comparable.
REQUIRED = ("dataset_sha256", "chunk_size", "k", "embedding_provider", "embedding_model", "commit")
# Expected to differ between models, or only describe where the same input was found.
IGNORED = {"provider", "model", "max_output_tokens", "docs", "dataset"}
THINKING_NOTE = (
    "\\* Gemini's thinking tokens are on top of its output tokens, while Claude's are already "
    "included in them, so raw output tokens are not directly comparable between providers. "
    "Calls that did not report a thinking count are treated as unknown, not zero, so the thinking "
    "tokens and Gemini's cost including thinking are lower bounds unless every call reported one."
)
LIMITATIONS = """- Embeddings were kept fixed: only the chat model changes between columns.
- Costs are estimates for the chat LLM only, from `docs/pricing.json`. They exclude embeddings and
  are not invoices; `n/a` means a price or a token count is missing.
- Token counts come from each provider's own tokenizer, so compare costs rather than tokens.
- Latency includes retries and rate-limit waits, which depend on the account tier.
- Each column is a single run, so small differences are not conclusive."""

Run = dict[str, Any]


class MismatchError(Exception):
    """The runs were not produced under the same conditions."""


def load_run(path: Path) -> Run:
    """Read one results file written by `python -m doc_agent.eval`."""
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run, dict) or not all(
        isinstance(run.get(key), kind)
        for key, kind in (("settings", dict), ("metrics", dict), ("results", list))
    ):
        raise ValueError(f"{path}: not an evaluation results file")
    run["path"] = path
    return run


def _labels(runs: list[Run]) -> list[str]:
    """Model names, numbered when the same name occurs more than once."""
    names = [run["settings"].get("model") or run["settings"].get("provider") for run in runs]
    return [
        f"{name} ({names[:i].count(name) + 1})" if names.count(name) > 1 else str(name)
        for i, name in enumerate(names)
    ]


def find_mismatches(runs: list[Run]) -> list[str]:
    """Describe every recorded condition that is missing or not the same in all runs."""
    problems = []
    keys = {key for run in runs for key in run["settings"]} - IGNORED
    for key in sorted(keys | set(REQUIRED)):
        values = [run["settings"].get(key) for run in runs]
        shown = " vs ".join(json.dumps(value, ensure_ascii=False) for value in values)
        if any(value != values[0] for value in values):
            problems.append(f"{key}: {shown}")
        elif key in REQUIRED and values[0] is None:
            problems.append(f"{key}: not recorded")
    if any(run["settings"].get("uncommitted_changes") for run in runs):
        problems.append("uncommitted_changes: a run used code that differs from its commit")
    ids = [[row["id"] for row in run["results"]] for run in runs]
    if any(sorted(other) != sorted(ids[0]) for other in ids):
        problems.append("question ids: " + " vs ".join(", ".join(other) for other in ids))
    return problems


def _number(value: Any, digits: int = 0) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[str]], left_columns: int = 1) -> str:
    align = ["---"] * left_columns + ["---:"] * (len(header) - left_columns)
    return "\n".join("| " + " | ".join(map(_cell, row)) + " |" for row in [header, align, *rows])


def _latencies(run: Run) -> list[float]:
    return [row["latency_ms"] for row in run["results"]]


def _metric_rows(runs: list[Run]) -> list[list[str]]:
    def row(label: str, get: Any, digits: int = 0) -> list[str]:
        return [label, *(_number(get(run), digits) for run in runs)]

    def usage(key: str) -> Any:
        return lambda run: run.get("usage", {}).get(key)

    rows = [
        row(label, lambda run, key=key: run["metrics"].get(key), 3)
        for key, label in (
            ("intent_accuracy", "Intent accuracy"),
            ("retrieval_hit_rate", "Retrieval hit rate"),
            ("key_fact_answer_rate", "Key-fact answer rate"),
            ("key_fact_context_rate", "Key-fact context rate"),
            ("invalid_citation_rate", "Invalid citation rate"),
        )
    ]
    for name, key, average in (
        ("Mean", "avg_latency_ms", mean),
        ("Median", "median_latency_ms", median),
    ):
        rows.append(
            row(
                f"{name} latency per question (ms)",
                lambda run, avg=average: avg(_latencies(run)) if run["results"] else None,
            )
        )
        nodes = {n for run in runs for n in run["metrics"].get(key, {}).get("per_node", {})}
        for node in sorted(nodes):
            rows.append(
                row(
                    f"{name} latency, {node} node (ms)",
                    lambda run, k=key, n=node: run["metrics"].get(k, {}).get("per_node", {}).get(n),
                )
            )
    rows += [
        row("LLM calls", usage("llm_calls")),
        row("Retries (included in calls)", usage("retries")),
        row("Input tokens", usage("input_tokens")),
        row("Output tokens \\*", usage("output_tokens")),
        ["Thinking tokens \\*", *(_thinking(run) for run in runs)],
        row("Estimated cost, chat LLM only (USD)", usage("llm_estimated_cost_usd"), 6),
        row(
            "Estimated cost, chat LLM only, including thinking (USD) \\*",
            usage("llm_estimated_cost_with_thinking_usd"),
            6,
        ),
        row("Language retries", usage("language_retries")),
        row("Failed answers (model unavailable)", lambda run: len(_failed(run))),
        row("Failed summary chunks", usage("failed_chunks")),
        row("Answers possibly cut off at the output cap", lambda run: len(_cut_off(run))),
    ]
    return rows


def _thinking(run: Run) -> str:
    """Reported thinking tokens and how many calls reported them; older files record neither."""
    usage = run.get("usage", {})
    reported = usage.get("thinking_tokens_reported_calls")
    if reported is None:
        return "n/a (not recorded)"
    total = _number(usage.get("thinking_tokens"))
    return f"{total} ({reported} of {usage.get('llm_calls')} calls reported)"


def _failed(run: Run) -> list[str]:
    return [row["id"] for row in run["results"] if row["answer"] == UNAVAILABLE]


def _cut_off(run: Run) -> list[str]:
    """Questions whose single QA or analysis call reached the output cap."""
    cap = run["settings"].get("max_output_tokens")
    if cap is None:
        return []
    cut = []
    for row in run["results"]:
        for name, node in row.get("usage", {}).get("per_node", {}).items():
            answered = node.get("llm_calls", 0) - node.get("retries", 0)
            if name in ("qa", "analysis") and answered and node.get("output_tokens") is not None:
                if node["output_tokens"] / answered >= cap:
                    cut.append(row["id"])
    return cut


def _missed(row: dict[str, Any]) -> list[str]:
    return row.get("missing_key_facts", {}).get("answer", [])


def _key_facts(row: dict[str, Any]) -> str:
    total = len(row.get("key_facts") or [])
    return f"{total - len(_missed(row))}/{total}" if total else "n/a"


def _sources(row: dict[str, Any]) -> list[tuple[str, int]]:
    return [(item["source"], item["position"]) for item in row.get("retrieved_sources", [])]


def _differences(rows: list[dict[str, Any]], labels: list[str]) -> list[str]:
    def describe(get: Any) -> str:
        pairs = zip(labels, rows, strict=True)
        return ", ".join(f"{label} = {get(row)}" for label, row in pairs)

    reasons = []
    if len({row["intent"] for row in rows}) > 1:
        reasons.append("intent: " + describe(lambda row: row["intent"]))
    if any(set(_missed(row)) != set(_missed(rows[0])) for row in rows):
        reasons.append(
            "missing key facts: " + describe(lambda row: "; ".join(_missed(row)) or "none")
        )
    if len({row["answer"] == UNAVAILABLE for row in rows}) > 1:
        reasons.append(
            "answered: " + describe(lambda row: "no" if row["answer"] == UNAVAILABLE else "yes")
        )
    if any(_sources(row) != _sources(rows[0]) for row in rows):
        reasons.append("retrieved context: " + describe(lambda row: f"{len(_sources(row))} chunks"))
    return reasons


def _section(runs: list[Run], mismatches: list[str]) -> str:
    labels = _labels(runs)
    first = runs[0]["settings"]
    by_id = [{row["id"]: row for row in run["results"]} for run in runs]
    # Only questions every run answered can be compared; the rest are listed as a mismatch.
    ids = [qid for qid in by_id[0] if all(qid in rows for rows in by_id)]
    store = first.get("vector_store")
    embedding = f"{first.get('embedding_provider')}:{first.get('embedding_model')}"
    if store == "memory":
        embedding += " (not called: the memory store searches by keyword)"

    parts = [
        _table(
            ["Run", "Provider", "Results file"],
            [
                [label, run["settings"].get("provider"), f"`{run['path'].as_posix()}`"]
                for label, run in zip(labels, runs, strict=True)
            ],
            left_columns=3,
        ),
        f"Embedding model: {embedding}. Vector store: {store}. "
        f"Dataset: `{first.get('dataset')}`. Chunk size: {first.get('chunk_size')}. "
        f"k: {first.get('k')}. Commit: `{first.get('commit')}`.",
    ]
    if mismatches:
        parts.append(
            "**Warning: these runs are not directly comparable** (`--allow-mismatch` was used):\n\n"
            + "\n".join(f"- {problem}" for problem in mismatches)
        )
    for label, run in zip(labels, runs, strict=True):
        if failed := _failed(run):
            parts.append(
                f"**Warning:** {label} gave no answer to {', '.join(failed)} because the model was "
                "unavailable; its scores include these failures."
            )
        if cut := _cut_off(run):
            parts.append(
                f"**Warning:** {label} reached its output cap on {', '.join(cut)}; "
                "those answers may be incomplete."
            )
    parts += ["### Metrics", _table(["Metric", *labels], _metric_rows(runs)), THINKING_NOTE]

    header = ["Question", "Expected intent"]
    for label in labels:
        header += [f"{label}: intent", f"{label}: key facts", f"{label}: latency (ms)"]
    rows = []
    for qid in ids:
        cells = [qid, by_id[0][qid]["expected_intent"]]
        for answers in by_id:
            row = answers[qid]
            cells += [row["intent"], _key_facts(row), _number(row["latency_ms"])]
        rows.append(cells)
    parts += ["### Per question", _table(header, rows, left_columns=2)]

    different = []
    for qid in ids:
        reasons = _differences([answers[qid] for answers in by_id], labels)
        if reasons:
            question = " ".join(by_id[0][qid]["question"].split())
            different.append(f"- **{qid}** ({question}): " + ". ".join(reasons))
    parts += [
        "### Questions where the models differ",
        "Compared on intent, key facts, retrieved context and failed answers; wording is not "
        "compared.",
        "\n".join(different) or "None.",
    ]
    return "\n\n".join(parts)


def build_report(
    runs: list[Run], summary_runs: list[Run] | None = None, *, allow_mismatch: bool = False
) -> tuple[str, list[str]]:
    """Return the Markdown report and the mismatches; raise unless they are allowed."""
    groups = [("Questions", runs)]
    if summary_runs:
        groups.append(("Summarization", summary_runs))
    found = []
    for name, group in groups:
        if len(group) < 2:
            raise ValueError(f"{name}: at least two results files are needed")
        found.append(find_mismatches(group))
    described = [
        f"{name}: {problem}"
        for (name, _), problems in zip(groups, found, strict=True)
        for problem in problems
    ]
    if described and not allow_mismatch:
        raise MismatchError("\n".join(described))
    parts = [
        "# LLM comparison",
        "Generated by `scripts/compare_llms.py` from saved evaluation results; do not edit.",
        "## How to read this",
        LIMITATIONS,
    ]
    for (name, group), problems in zip(groups, found, strict=True):
        parts += [f"## {name}", _section(group, problems)]
    return "\n\n".join(parts) + "\n", described


def main(argv: list[str] | None = None) -> int:
    """Compare results files; return 1 without writing when the runs are not comparable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="two or more results JSON files")
    parser.add_argument(
        "--summary", type=Path, nargs="+", help="results files of the summarization runs"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-mismatch", action="store_true")
    args = parser.parse_args(argv)
    try:
        runs = [load_run(path) for path in args.results]
        summary_runs = [load_run(path) for path in args.summary or []]
        if args.out.resolve() == DEFAULT_OUT.resolve() and any(
            run["settings"].get("provider") == "fake" for run in [*runs, *summary_runs]
        ):
            parser.error(f"{DEFAULT_OUT} is for real results only: use --out for fake runs")
        report, mismatches = build_report(runs, summary_runs, allow_mismatch=args.allow_mismatch)
    except MismatchError as error:
        print(f"Refusing to compare: the runs differ.\n{error}", file=sys.stderr)
        print("Use --allow-mismatch to compare them anyway.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if mismatches:
        print("Comparing despite differences:\n" + "\n".join(mismatches), file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Comparison written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
