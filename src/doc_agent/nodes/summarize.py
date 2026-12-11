import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from typing import Any, TypeVar

from doc_agent.nodes._backmatter import drop_back_matter
from doc_agent.nodes._cleanup import clean_summary
from doc_agent.nodes._language import (
    ENGLISH,
    detect_document_language,
    summary_instruction,
)
from doc_agent.nodes._utils import LLM_UNAVAILABLE, SUMMARIZE_TIMEOUT, guard_llm_errors, reply
from doc_agent.prompts import SUMMARIZE_CHUNK, SUMMARIZE_REDUCE
from doc_agent.services.base import Chunk, LLMService, SummaryBudget, VectorStore
from doc_agent.services.errors import (
    LLMError,
    ProviderAccessError,
    RequestDeadlineExceeded,
    request_remaining_s,
)
from doc_agent.state import AgentState

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def _parallel_map(func: Callable[[T], R], items: list[T], workers: int) -> list[R | None]:
    """Collect completed results in order, without waiting past the request deadline."""
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(copy_context().run, func, item): i for i, item in enumerate(items)}
    results: list[R | None] = [None] * len(items)
    try:
        pending = set(futures)
        while pending:
            done, pending = wait(
                pending, timeout=request_remaining_s(), return_when=FIRST_COMPLETED
            )
            if not done:
                remaining = request_remaining_s()
                if remaining is None or remaining > 0:
                    continue
                break
            for future in done:
                try:
                    results[futures[future]] = future.result()
                except RequestDeadlineExceeded:
                    logger.warning("summarize: worker reached the request deadline")
        return results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def select_summary_chunks(
    chunks: list[Chunk], min_chunk_chars: int = 0, sample_ratio: float = 1.0
) -> list[Chunk]:
    """Filter short chunks, then select a deterministic sample while preserving document order."""
    filtered = [chunk for chunk in chunks if len(chunk.text.strip()) >= min_chunk_chars]
    if not filtered or sample_ratio == 1.0:
        return filtered
    sample_count = max(1, math.ceil(len(filtered) * sample_ratio))
    if sample_count == 1:
        return filtered[:1]
    indices = {
        round(index * (len(filtered) - 1) / (sample_count - 1)) for index in range(sample_count)
    }
    return [chunk for index, chunk in enumerate(filtered) if index in indices]


def make_summarize(
    llm: LLMService,
    store: VectorStore,
    workers: int = 2,
    group_size: int = 8,
    min_chunk_chars: int = 0,
    sample_ratio: float = 1.0,
    skip_references: bool = False,
    retry_pause_s: float = 20.0,
    budget: SummaryBudget | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a node that summarizes eligible chunks and reduces their partial summaries."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if group_size < 2:
        raise ValueError("group_size must be at least 2")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must not be negative")
    if not 0 < sample_ratio <= 1:
        raise ValueError("sample_ratio must be greater than 0 and at most 1")
    if not math.isfinite(retry_pause_s) or retry_pause_s < 0:
        raise ValueError("retry_pause_s must be finite and not negative")

    def available() -> bool:
        remaining = request_remaining_s()
        return remaining is None or remaining > 0

    instruction = {"text": summary_instruction(ENGLISH)}

    def map_chunk(chunk: Chunk) -> str | None:
        if not available():
            return None
        try:
            result = clean_summary(
                llm.invoke(
                    SUMMARIZE_CHUNK.format(
                        chunk=chunk.text, language_instruction=instruction["text"]
                    )
                )
            )
            if not result:
                logger.warning("summarize: chunk returned empty output")
            return result or None
        except RequestDeadlineExceeded:
            logger.warning("summarize: chunk reached the request deadline")
            return None
        except ProviderAccessError:
            raise
        except LLMError as error:
            logger.warning("summarize: chunk failed: %s", type(error).__name__)
            return None

    def merge(group: list[str]) -> tuple[str, bool]:
        if len(group) == 1:
            return group[0], False
        bullets = "\n".join(f"- {summary}" for summary in group)
        for _ in range(2):
            if not available():
                break
            try:
                result = clean_summary(
                    llm.invoke(
                        SUMMARIZE_REDUCE.format(
                            partials=bullets, language_instruction=instruction["text"]
                        )
                    )
                )
                if result:
                    return result, False
                logger.warning("summarize: merge returned empty output")
            except RequestDeadlineExceeded:
                logger.warning("summarize: merge reached the request deadline")
                break
            except ProviderAccessError:
                raise
            except LLMError as error:
                logger.warning("summarize: merge failed: %s", type(error).__name__)
        return "\n\n".join(group), True

    def run(state: AgentState) -> dict:
        chunks = store.all_chunks()
        if not chunks:
            return reply(
                "No documents have been ingested yet.",
                context=[],
                sources=[],
                failed_chunks=0,
                recovered_chunks=0,
                failed_merges=0,
            )
        if skip_references:
            chunks, skipped = drop_back_matter(chunks)
            logger.info("summarize: skipped %d back-matter chunks", skipped)
        summary_chunks = select_summary_chunks(chunks, min_chunk_chars, sample_ratio)
        if not summary_chunks:
            return reply(
                "No document chunks meet the configured minimum content length.",
                context=[],
                sources=[],
                failed_chunks=0,
                recovered_chunks=0,
                failed_merges=0,
            )
        refusal = budget.start_summary() if budget is not None else None
        if refusal:
            # run_guarded fills in the zero summary counts.
            return reply(refusal, context=[], sources=[])
        step = max(1, len(summary_chunks) // 5)
        sample = " ".join(chunk.text[:500] for chunk in summary_chunks[::step])
        instruction["text"] = summary_instruction(detect_document_language(sample))
        summaries = _parallel_map(map_chunk, summary_chunks, workers)
        failed_indices = [i for i, summary in enumerate(summaries) if not summary]
        recovered_chunks = 0
        if failed_indices and available():
            remaining = request_remaining_s()
            pause = min(retry_pause_s, remaining) if remaining is not None else retry_pause_s
            if pause:
                time.sleep(pause)
            if available():
                retries = _parallel_map(
                    map_chunk, [summary_chunks[i] for i in failed_indices], workers
                )
                for index, result in zip(failed_indices, retries, strict=True):
                    if result:
                        summaries[index] = result
                        recovered_chunks += 1
        failed_chunks = sum(not summary for summary in summaries)
        parts = [summary for summary in summaries if summary]
        failed_merges = 0
        if not parts:
            answer = LLM_UNAVAILABLE if available() else SUMMARIZE_TIMEOUT
            return reply(
                answer,
                context=[],
                sources=[],
                failed_chunks=failed_chunks,
                recovered_chunks=recovered_chunks,
                failed_merges=failed_merges,
            )
        while len(parts) > 1 and available():
            groups = [parts[i : i + group_size] for i in range(0, len(parts), group_size)]
            logger.info("summarize: merging %d summaries into %d", len(parts), len(groups))
            merged = _parallel_map(merge, groups, workers)
            parts = []
            for group, result in zip(groups, merged, strict=True):
                if result is None:
                    parts.append("\n\n".join(group))
                    failed_merges += len(group) > 1
                else:
                    text, failed = result
                    parts.append(text)
                    failed_merges += failed
        answer = "\n\n".join(parts)
        if failed_chunks:
            answer += (
                f"\n\nNote: {failed_chunks} of {len(summary_chunks)} parts could not be processed "
                "because the language model was unavailable."
            )
        elif not available() and (failed_merges or len(parts) > 1):
            answer += "\n\nNote: The summary could not be fully combined within the time limit."
        # Summaries are not cited per chunk; empty sources also clear stale ones from earlier turns.
        return reply(
            answer,
            context=summary_chunks,
            sources=[],
            failed_chunks=failed_chunks,
            recovered_chunks=recovered_chunks,
            failed_merges=failed_merges,
        )

    guarded = guard_llm_errors("summarize", run)

    def run_guarded(state: AgentState) -> dict[str, Any]:
        result = guarded(state)
        for key in ("failed_chunks", "recovered_chunks", "failed_merges"):
            result.setdefault(key, 0)
        return result

    return run_guarded
