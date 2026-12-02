import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, TypeVar

from doc_agent.nodes._backmatter import drop_back_matter
from doc_agent.nodes._cleanup import clean_summary
from doc_agent.nodes._utils import guard_llm_errors, reply
from doc_agent.prompts import SUMMARIZE_CHUNK, SUMMARIZE_REDUCE
from doc_agent.services.base import Chunk, LLMService, VectorStore
from doc_agent.state import AgentState

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def _parallel_map(func: Callable[[T], R], items: list[T], workers: int) -> list[R]:
    """Like `map` on a thread pool: results keep input order and the first error stops the rest."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(copy_context().run, func, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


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

    # `llm` already retries rate limits itself (see `call_with_retry`); a second layer here would
    # multiply the attempts, so a worker's failure after those retries stops the summary.
    def merge(group: list[str]) -> str:
        if len(group) == 1:
            return group[0]
        bullets = "\n".join(f"- {summary}" for summary in group)
        return clean_summary(llm.invoke(SUMMARIZE_REDUCE.format(partials=bullets)))

    def run(state: AgentState) -> dict:
        chunks = store.all_chunks()
        if not chunks:
            return reply("No documents have been ingested yet.", context=[], sources=[])
        if skip_references:
            chunks, skipped = drop_back_matter(chunks)
            logger.info("summarize: skipped %d back-matter chunks", skipped)
        summary_chunks = select_summary_chunks(chunks, min_chunk_chars, sample_ratio)
        if not summary_chunks:
            return reply(
                "No document chunks meet the configured minimum content length.",
                context=[],
                sources=[],
            )
        summaries = _parallel_map(
            lambda chunk: clean_summary(llm.invoke(SUMMARIZE_CHUNK.format(chunk=chunk.text))),
            summary_chunks,
            workers,
        )
        while len(summaries) > 1:
            groups = [summaries[i : i + group_size] for i in range(0, len(summaries), group_size)]
            logger.info("summarize: merging %d summaries into %d", len(summaries), len(groups))
            summaries = _parallel_map(merge, groups, workers)
        # Summaries are not cited per chunk; empty sources also clear stale ones from earlier turns.
        return reply(summaries[0], context=summary_chunks, sources=[])

    return guard_llm_errors("summarize", run)
