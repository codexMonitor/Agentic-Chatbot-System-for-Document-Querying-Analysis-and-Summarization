import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from doc_agent.config import Settings, load_settings
from doc_agent.eval.metrics import calculate_key_fact_metrics, calculate_metrics
from doc_agent.graph import build_graph, memory_checkpointer
from doc_agent.nodes._backmatter import drop_back_matter
from doc_agent.nodes._utils import LLM_UNAVAILABLE
from doc_agent.nodes.summarize import select_summary_chunks
from doc_agent.services import Services, build_services
from doc_agent.services.base import Chunk, LLMService
from doc_agent.services.container import select_chat_settings
from doc_agent.services.errors import IndexMismatchError, LLMError, ProviderAccessError
from doc_agent.services.ingestion import LOADERS, load_file_chunks
from doc_agent.services.llm import ANTHROPIC_MAX_TOKENS
from doc_agent.services.pricing import attach_costs
from doc_agent.services.usage import (
    SUMMARY_COUNTS,
    UsageTracker,
    add_summary_counts,
    aggregate_usage,
)

_REQUIRED_FIELDS = {
    "id",
    "question",
    "reference_answer",
    "source_docs",
    "expected_intent",
}
_OPTIONAL_FIELDS = {"key_facts"}
_INTENTS = {"qa", "analysis", "summarize"}
_NODE_TIMING_PATTERN = re.compile(r"node=([\w-]+) duration_ms=(\d+)")
_JUDGE_METRICS = {
    "faithfulness": None,
    "answer_relevance": None,
    "context_relevance": None,
}
_NODE_LOGGER_NAME = "doc_agent.nodes._utils"
_REPO_ROOT = Path(__file__).resolve().parents[3]


class EvaluationAborted(Exception):
    """The chat provider rejected the first call, so every other call would fail too.

    Deliberately not an `LLMError`: the graph nodes turn those into friendly answers.
    """


class _FirstCallGuard:
    """Abort the run when the provider rejects the first call (key, credit, model name)."""

    def __init__(self, llm: LLMService) -> None:
        self._llm = llm
        self._first = True

    def invoke(self, prompt: str) -> str:
        first, self._first = self._first, False
        try:
            return self._llm.invoke(prompt)
        except LLMError as error:
            if first and _is_rejected(error):
                raise EvaluationAborted(
                    "Evaluation aborted: the first LLM call was rejected, so no results were "
                    f"saved. {error}"
                ) from error
            raise


def _is_rejected(error: LLMError) -> bool:
    """True for access errors and other client errors, such as an unknown model (404)."""
    cause = error.__cause__
    status = getattr(cause, "status_code", None) or getattr(cause, "code", None)
    client_error = isinstance(status, int) and 400 <= status < 500
    return isinstance(error, ProviderAccessError) or (client_error and not error.retryable)


@dataclass(frozen=True)
class _PreparedDocument:
    path: Path
    chunks: list[str]


class _NodeTimingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.durations_ms: dict[str, list[float]] = {}

    def emit(self, record: logging.LogRecord) -> None:
        match = _NODE_TIMING_PATTERN.search(record.getMessage())
        if match:
            node, duration = match.groups()
            self.durations_ms.setdefault(node, []).append(float(duration))


def _read_dataset(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if (
            not isinstance(row, dict)
            or not _REQUIRED_FIELDS.issubset(row)
            or set(row) - (_REQUIRED_FIELDS | _OPTIONAL_FIELDS)
        ):
            raise ValueError(
                f"{path}:{line_number}: expected required fields {_REQUIRED_FIELDS} "
                f"and optional fields {_OPTIONAL_FIELDS}"
            )
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError(f"{path}:{line_number}: id must be a non-empty string")
        if row["id"] in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate id {row['id']!r}")
        seen_ids.add(row["id"])
        for field in ("question", "reference_answer"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"{path}:{line_number}: {field} must be a non-empty string")
        if not isinstance(row["source_docs"], list) or not all(
            isinstance(source, str) and source for source in row["source_docs"]
        ):
            raise ValueError(f"{path}:{line_number}: source_docs must be a list of strings")
        if "key_facts" in row and (
            not isinstance(row["key_facts"], list)
            or not all(isinstance(fact, str) and fact.strip() for fact in row["key_facts"])
        ):
            raise ValueError(f"{path}:{line_number}: key_facts must be a list of non-empty strings")
        if not isinstance(row["expected_intent"], str) or row["expected_intent"] not in _INTENTS:
            raise ValueError(f"{path}:{line_number}: invalid expected_intent")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: dataset has no rows")
    return rows


def _select_rows(
    rows: list[dict[str, Any]], ids: list[str] | None, include_summarize: bool
) -> list[dict[str, Any]]:
    if ids is None:
        return rows
    unknown = sorted(set(ids) - {row["id"] for row in rows})
    if unknown:
        raise ValueError(f"--ids not in the dataset: {', '.join(unknown)}")
    selected = [row for row in rows if row["id"] in ids]
    summaries = [row["id"] for row in selected if row["expected_intent"] == "summarize"]
    if summaries and not include_summarize:
        raise ValueError(
            f"--ids selects summarize question(s) {', '.join(summaries)}: add --include-summarize"
        )
    return selected


def _chat_model(settings: Settings) -> str:
    return settings.anthropic_model if settings.llm_provider == "anthropic" else settings.llm_model


def _git_state() -> dict[str, Any]:
    """Commit hash and whether tracked files differ from it; nulls when git is unavailable."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=_REPO_ROOT, check=True, capture_output=True, encoding="utf-8"
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            # Untracked files are ignored: the first run's own results file must not count.
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_out_path(settings: Settings) -> Path:
    parts = [
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        settings.llm_provider,
        re.sub(r"[^\w.-]+", "-", _chat_model(settings)),
    ]
    return Path("eval") / "results" / ("-".join(part for part in parts if part) + ".json")


def _prepare_documents(docs_dir: Path, settings: Settings) -> list[_PreparedDocument]:
    if not docs_dir.is_dir():
        raise ValueError(f"documents directory does not exist: {docs_dir}")
    paths = sorted(
        (path for path in docs_dir.iterdir() if path.is_file() and path.suffix.lower() in LOADERS),
        key=lambda path: path.name.casefold(),
    )
    if not paths:
        raise ValueError(f"no supported documents found in {docs_dir}")
    return [
        _PreparedDocument(
            path,
            load_file_chunks(
                path,
                settings.summarize_chunk_size or settings.chunk_size,
                settings.chunk_overlap,
                max_upload_mb=settings.max_upload_mb,
                max_table_rows=settings.max_table_rows,
                max_table_cells=settings.max_table_cells,
                include_hidden_sheets=settings.include_hidden_sheets,
            ),
        )
        for path in paths
    ]


def _reduce_call_count(n_chunks: int, group_size: int) -> int:
    calls = 0
    while n_chunks > 1:
        remainder = n_chunks % group_size
        groups = (n_chunks + group_size - 1) // group_size
        calls += groups - int(remainder == 1)
        n_chunks = groups
    return calls


def _expected_llm_calls(rows: list[dict[str, Any]], n_chunks: int, group_size: int) -> int:
    calls = 0
    for row in rows:
        calls += 1  # router
        if row["expected_intent"] == "summarize":
            calls += n_chunks + _reduce_call_count(n_chunks, group_size)
        else:
            calls += 1  # QA or analysis response, assuming a non-empty context
    return calls


def _unavailable_judge(reason: str) -> tuple[dict[str, None], dict[str, Any]]:
    return dict(_JUDGE_METRICS), {"status": "unavailable", "reason": reason}


def _judge_results(
    results: list[dict[str, Any]], settings: Settings, requested: bool
) -> tuple[dict[str, float | None], dict[str, Any]]:
    if not requested:
        return dict(_JUDGE_METRICS), {"status": "disabled", "reason": "--judge was not set"}
    if settings.llm_provider != "gemini":
        return _unavailable_judge("--judge requires DOC_AGENT_LLM_PROVIDER=gemini")
    if not os.environ.get("GEMINI_API_KEY"):
        return _unavailable_judge("GEMINI_API_KEY is not configured")
    if not settings.llm_model or not settings.embedding_model:
        return _unavailable_judge(
            "DOC_AGENT_LLM_MODEL and DOC_AGENT_EMBEDDING_MODEL are required for --judge"
        )
    try:
        from ragas.embeddings import GoogleEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness
    except ImportError:
        return _unavailable_judge("Ragas is not installed; install the optional `eval` extra")

    from doc_agent.services._gemini import make_gemini_client

    client = make_gemini_client(settings)
    judge_llm = llm_factory(settings.llm_model, provider="google", client=client)
    embeddings = GoogleEmbeddings(client=client, model=settings.embedding_model)
    scorers = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevance": AnswerRelevancy(llm=judge_llm, embeddings=embeddings),
        "context_relevance": ContextRelevance(llm=judge_llm),
    }
    scores: dict[str, list[float]] = {name: [] for name in scorers}
    for result in results:
        inputs = {
            "user_input": result["question"],
            "response": result["answer"],
            "retrieved_contexts": result["retrieved_contexts"],
        }
        for name, scorer in scorers.items():
            scores[name].append(float(scorer.score(**inputs).value))
    return (
        {name: mean(values) if values else None for name, values in scores.items()},
        {"status": "completed", "reason": None},
    )


def run_evaluation(
    dataset_path: Path,
    docs_dir: Path,
    settings: Settings,
    *,
    out_path: Path | None = None,
    include_summarize: bool = False,
    limit: int | None = None,
    ids: list[str] | None = None,
    judge: bool = False,
    services: Services | None = None,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run offline or provider-backed questions and save metrics plus per-call usage."""
    rows = _select_rows(_read_dataset(dataset_path), ids, include_summarize)
    if limit is not None:
        rows = rows[:limit]
    skipped = [
        row for row in rows if not include_summarize and row["expected_intent"] == "summarize"
    ]
    run_rows = [row for row in rows if include_summarize or row["expected_intent"] != "summarize"]
    documents = _prepare_documents(docs_dir, settings)
    stored_chunks = [
        Chunk(text, document.path.name, position)
        for document in documents
        for position, text in enumerate(document.chunks)
    ]
    summary_candidates = stored_chunks
    skipped_chunks = 0
    if settings.summarize_skip_references:
        summary_candidates, skipped_chunks = drop_back_matter(stored_chunks)
    n_chunks = len(
        select_summary_chunks(
            summary_candidates,
            settings.min_chunk_chars,
            settings.summarize_sample_ratio,
        )
    )
    expected_calls = _expected_llm_calls(run_rows, n_chunks, settings.summarize_group_size)
    if settings.summarize_skip_references and any(
        row["expected_intent"] == "summarize" for row in run_rows
    ):
        print_fn(f"Skipped back-matter chunks: {skipped_chunks}")
    print_fn(
        f"Expected LLM calls: {expected_calls} "
        "(estimate; excludes embeddings and optional Ragas judge calls)."
    )

    model = _chat_model(settings)
    git_state = _git_state()
    services = services or build_services(settings)
    ingest_tracker = UsageTracker()
    with ingest_tracker.activate():
        for document in documents:
            services.store.add(document.path.name, document.chunks)
    other_sources = set(services.store.sources()) - {doc.path.name for doc in documents}
    if other_sources:
        print_fn(
            f"Warning: the vector store also holds {len(other_sources)} document(s) outside "
            "--docs; they can be retrieved and summarized. Use a fresh DOC_AGENT_PERSIST_DIR."
        )
    graph = build_graph(
        Services(llm=_FirstCallGuard(services.llm), store=services.store),
        settings,
        memory_checkpointer(),
    )

    timing_handler = _NodeTimingHandler()
    node_logger = logging.getLogger(_NODE_LOGGER_NAME)
    original_level = node_logger.level
    node_logger.setLevel(logging.INFO)
    node_logger.addHandler(timing_handler)
    results: list[dict[str, Any]] = []
    usage_snapshots = [ingest_tracker.snapshot()]
    try:
        for row in run_rows:
            start = time.perf_counter()
            tracker = UsageTracker()
            with tracker.activate():
                result = graph.invoke(
                    {"messages": [("user", row["question"])]},
                    {"configurable": {"thread_id": f"eval-{row['id']}"}},
                )
            latency_ms = (time.perf_counter() - start) * 1000
            snapshot = add_summary_counts(tracker.snapshot(), result)
            question_usage = attach_costs(
                snapshot,
                settings.llm_provider,
                model,
                embedding_provider=settings.embedding_provider,
                embedding_model=settings.embedding_model,
            )
            question_usage["latency_ms"] = round(latency_ms, 2)
            usage_snapshots.append(snapshot)
            chunks = result.get("context") or []
            sources = result.get("sources") or []
            result_row = {
                "id": row["id"],
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "source_docs": row["source_docs"],
                "expected_intent": row["expected_intent"],
                "intent": result["intent"],
                "answer": result["answer"],
                "retrieved_contexts": [chunk.text for chunk in chunks],
                "retrieved_sources": [
                    {"source": chunk.source, "position": chunk.position} for chunk in chunks
                ],
                "sources": sources,
                "latency_ms": round(latency_ms, 2),
                "usage": question_usage,
                **{key: snapshot[key] for key in SUMMARY_COUNTS},
            }
            if "key_facts" in row:
                result_row["key_facts"] = row["key_facts"]
            results.append(result_row)
    finally:
        node_logger.removeHandler(timing_handler)
        node_logger.setLevel(original_level)

    metrics = calculate_metrics(results, timing_handler.durations_ms)
    if not any(row["intent"] == "summarize" for row in results):
        skipped_chunks = 0
    total_usage = attach_costs(
        aggregate_usage(usage_snapshots),
        settings.llm_provider,
        model,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
    )
    judge_metrics, judge_status = _judge_results(results, settings, judge)
    metrics.update(judge_metrics)
    unavailable = sum(row["answer"] == LLM_UNAVAILABLE for row in results)
    destination = out_path or _default_out_path(settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "schema_version": 1,
        "settings": {
            "chunk_size": settings.chunk_size,
            "summarize_chunk_size": settings.summarize_chunk_size or settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "summarize_group_size": settings.summarize_group_size,
            "summarize_workers": settings.summarize_workers,
            "summarize_retry_pause_s": settings.summarize_retry_pause_s,
            "min_chunk_chars": settings.min_chunk_chars,
            "summarize_sample_ratio": settings.summarize_sample_ratio,
            "summarize_skip_references": settings.summarize_skip_references,
            "k": settings.retrieval_k,
            "provider": settings.llm_provider,
            "model": model,
            "max_output_tokens": (
                ANTHROPIC_MAX_TOKENS if settings.llm_provider == "anthropic" else None
            ),
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "vector_store": settings.vector_store,
            "other_indexed_documents": len(other_sources),
            "dataset": dataset_path.as_posix(),
            "dataset_sha256": _sha256(dataset_path),
            "docs": str(docs_dir),
            "docs_sha256": {doc.path.name: _sha256(doc.path) for doc in documents},
            **git_state,
        },
        "counts": {
            "dataset_rows": len(rows),
            "run": len(results),
            "skipped": len(skipped),
            "skipped_chunks": skipped_chunks,
            "llm_calls_expected": expected_calls,
            "llm_calls_actual": total_usage["llm_calls"],
            "unavailable_answers": unavailable,
        },
        "usage": {**total_usage, "skipped_chunks": skipped_chunks},
        "metrics": metrics,
        "judge": judge_status,
        "results": results,
    }
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print_fn(
        f"Actual LLM calls: {total_usage['llm_calls']} "
        "(pipeline calls; embeddings and judge excluded)."
    )
    if unavailable:
        print_fn(
            f"Warning: {unavailable} of {len(results)} answers failed because the language model "
            "was unavailable. Do not use this run for a comparison."
        )
    if all(value is None for value in judge_metrics.values()):
        print_fn(f"Judge metrics: null ({judge_status['reason']}).")
    print_fn(f"Results written to {destination}")
    return output


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _group_size(value: str) -> int:
    number = _positive_int(value)
    if number < 2:
        raise argparse.ArgumentTypeError("must be at least 2")
    return number


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def _id_list(value: str) -> list[str]:
    ids = [part.strip() for part in value.split(",") if part.strip()]
    if not ids:
        raise argparse.ArgumentTypeError("must list at least one question id")
    return ids


def _sample_ratio(value: str) -> float:
    try:
        ratio = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number in (0, 1]") from error
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return ratio


def rescore_results(
    results_path: Path,
    dataset_path: Path,
    out_path: Path,
    *,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Recalculate key-fact metrics in an existing result file without model calls."""
    try:
        output = json.loads(results_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{results_path}: invalid JSON: {error.msg}") from error
    if not isinstance(output, dict) or not isinstance(output.get("results"), list):
        raise ValueError(f"{results_path}: expected a results JSON object with a results list")
    if not isinstance(output.get("metrics"), dict):
        raise ValueError(f"{results_path}: expected a metrics object")

    dataset = {row["id"]: row for row in _read_dataset(dataset_path)}
    seen_ids: set[str] = set()
    for result in output["results"]:
        if not isinstance(result, dict) or not isinstance(result.get("id"), str):
            raise ValueError(f"{results_path}: each result must have a string id")
        result_id = result["id"]
        if result_id in seen_ids:
            raise ValueError(f"{results_path}: duplicate result id {result_id!r}")
        seen_ids.add(result_id)
        row = dataset.get(result_id)
        if row is None:
            raise ValueError(f"{results_path}: result id {result_id!r} is not in {dataset_path}")
        if "key_facts" in row:
            if not isinstance(result.get("answer"), str):
                raise ValueError(f"{results_path}: result {result_id!r} has no answer string")
            contexts = result.get("retrieved_contexts")
            if not isinstance(contexts, list) or not all(
                isinstance(context, str) for context in contexts
            ):
                raise ValueError(
                    f"{results_path}: result {result_id!r} has no retrieved_contexts string list"
                )
            result["key_facts"] = row["key_facts"]
        else:
            result.pop("key_facts", None)
            result.pop("missing_key_facts", None)

    output["metrics"].update(calculate_key_fact_metrics(output["results"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_fn(f"Rescored {len(output['results'])} result rows without LLM calls: {out_path}")
    return output


def _rescore_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Recalculate key-fact metrics without LLM calls.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rescore_results(args.results, args.dataset, args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse evaluation or rescore arguments and dispatch the requested operation."""
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "rescore":
        return _rescore_main(argv[1:])
    parser = argparse.ArgumentParser(description="Evaluate doc_agent on a JSONL question set.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True, help="directory of documents to ingest")
    parser.add_argument("--provider", help="chat LLM provider; embeddings are not changed")
    parser.add_argument("--model", help="chat model name for the selected provider")
    parser.add_argument("--ids", type=_id_list, help="run only these comma-separated question ids")
    parser.add_argument("--include-summarize", action="store_true")
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--k", type=_positive_int)
    parser.add_argument("--chunk-size", type=_positive_int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--summarize-group-size", type=_group_size)
    parser.add_argument("--summarize-chunk-size", type=_positive_int)
    parser.add_argument("--summarize-workers", type=_positive_int)
    parser.add_argument("--min-chunk-chars", type=_nonnegative_int)
    parser.add_argument("--summarize-sample-ratio", type=_sample_ratio)
    parser.add_argument("--summarize-skip-references", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    settings = load_settings()
    try:
        settings = select_chat_settings(settings, args.provider, args.model)
    except ValueError as error:
        parser.error(str(error))
    overrides: dict[str, int | float] = {}
    if args.k is not None:
        overrides["retrieval_k"] = args.k
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if args.summarize_group_size is not None:
        overrides["summarize_group_size"] = args.summarize_group_size
    if args.summarize_chunk_size is not None:
        overrides["summarize_chunk_size"] = args.summarize_chunk_size
    if args.summarize_workers is not None:
        overrides["summarize_workers"] = args.summarize_workers
    if args.min_chunk_chars is not None:
        overrides["min_chunk_chars"] = args.min_chunk_chars
    if args.summarize_sample_ratio is not None:
        overrides["summarize_sample_ratio"] = args.summarize_sample_ratio
    if args.summarize_skip_references:
        overrides["summarize_skip_references"] = True
    settings = replace(settings, **overrides)
    if settings.chunk_size <= 0 or not 0 <= settings.chunk_overlap < settings.chunk_size:
        parser.error("--chunk-overlap must satisfy 0 <= overlap < chunk-size")
    summary_chunk_size = settings.summarize_chunk_size or settings.chunk_size
    if settings.chunk_overlap >= summary_chunk_size:
        parser.error("--chunk-overlap must be smaller than --summarize-chunk-size")
    try:
        _select_rows(_read_dataset(args.dataset), args.ids, args.include_summarize)
        services = build_services(settings)
    except (OSError, ValueError, LLMError, IndexMismatchError) as error:
        parser.error(str(error))
    try:
        run_evaluation(
            args.dataset,
            args.docs,
            settings,
            services=services,
            out_path=args.out,
            include_summarize=args.include_summarize,
            limit=args.limit,
            ids=args.ids,
            judge=args.judge,
        )
    except EvaluationAborted as error:
        print(error, file=sys.stderr)
        return 1
    return 0
