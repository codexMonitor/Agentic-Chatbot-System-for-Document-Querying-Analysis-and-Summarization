from __future__ import annotations

import re
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from doc_agent.services.base import LLMService

_TASK_RE = re.compile(r"### TASK: (\w+)")
SUMMARY_COUNTS = ("failed_chunks", "recovered_chunks", "failed_merges")
_TASK_NODES = {
    "analysis": "analysis",
    "chat": "chat",
    "qa": "qa",
    "rewrite": "rewrite",
    "route": "router",
    "summarize_chunk": "summarize",
    "summarize_reduce": "summarize",
}


@dataclass
class _LLMCall:
    node: str
    retry: bool = False
    responded: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None


@dataclass
class _EmbeddingCall:
    retry: bool = False
    input_tokens: int | None = None


_ACTIVE_TRACKER: ContextVar[UsageTracker | None] = ContextVar(
    "doc_agent_usage_tracker", default=None
)
_ACTIVE_LLM_CALL: ContextVar[tuple[UsageTracker, int] | None] = ContextVar(
    "doc_agent_active_llm_call", default=None
)
_ACTIVE_EMBEDDING_CALL: ContextVar[tuple[UsageTracker, int] | None] = ContextVar(
    "doc_agent_active_embedding_call", default=None
)


class UsageTracker:
    """Thread-safe per-run usage records for LLM and embedding requests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm_calls: list[_LLMCall] = []
        self._embedding_calls: list[_EmbeddingCall] = []

    @contextmanager
    def activate(self) -> Iterator[UsageTracker]:
        """Make this tracker available to provider calls in the current execution context."""
        token = _ACTIVE_TRACKER.set(self)
        try:
            yield self
        finally:
            _ACTIVE_TRACKER.reset(token)

    @contextmanager
    def llm_call(self, node: str) -> Iterator[None]:
        """Record one LLM attempt and associate provider usage with that attempt."""
        with self._lock:
            index = len(self._llm_calls)
            self._llm_calls.append(_LLMCall(node=node))
        token = _ACTIVE_LLM_CALL.set((self, index))
        try:
            yield
        finally:
            _ACTIVE_LLM_CALL.reset(token)

    @contextmanager
    def embedding_call(self) -> Iterator[None]:
        """Record one embedding attempt and associate provider usage with that attempt."""
        with self._lock:
            index = len(self._embedding_calls)
            self._embedding_calls.append(_EmbeddingCall())
        token = _ACTIVE_EMBEDDING_CALL.set((self, index))
        try:
            yield
        finally:
            _ACTIVE_EMBEDDING_CALL.reset(token)

    def record_retry(self) -> None:
        """Record a provider retry as a distinct attempted call."""
        llm_call = _ACTIVE_LLM_CALL.get()
        if llm_call is not None and llm_call[0] is self:
            tracker, _ = llm_call
            with tracker._lock:
                index = len(tracker._llm_calls)
                node = tracker._llm_calls[llm_call[1]].node
                tracker._llm_calls.append(_LLMCall(node=node, retry=True))
            _ACTIVE_LLM_CALL.set((tracker, index))
            return

        embedding_call = _ACTIVE_EMBEDDING_CALL.get()
        if embedding_call is not None and embedding_call[0] is self:
            tracker, _ = embedding_call
            with tracker._lock:
                index = len(tracker._embedding_calls)
                tracker._embedding_calls.append(_EmbeddingCall(retry=True))
            _ACTIVE_EMBEDDING_CALL.set((tracker, index))

    def record_llm_usage(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        thinking_tokens: int | None = None,
    ) -> None:
        """Attach token counts to the active attempt and mark it as answered."""
        active = _ACTIVE_LLM_CALL.get()
        if active is not None and active[0] is self:
            with self._lock:
                call = self._llm_calls[active[1]]
                call.responded = True
                call.input_tokens = input_tokens
                call.output_tokens = output_tokens
                call.thinking_tokens = thinking_tokens

    def record_embedding_usage(self, input_tokens: int | None) -> None:
        """Attach response-reported token counts to the active embedding attempt."""
        active = _ACTIVE_EMBEDDING_CALL.get()
        if active is not None and active[0] is self:
            with self._lock:
                self._embedding_calls[active[1]].input_tokens = input_tokens

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-ready copy of per-node and total usage."""
        with self._lock:
            llm_calls = list(self._llm_calls)
            embedding_calls = list(self._embedding_calls)
        by_node: dict[str, list[_LLMCall]] = defaultdict(list)
        for call in llm_calls:
            by_node[call.node].append(call)
        return {
            "llm_calls": len(llm_calls),
            "retries": sum(call.retry for call in llm_calls),
            "input_tokens": _llm_total(llm_calls, "input_tokens"),
            "output_tokens": _llm_total(llm_calls, "output_tokens"),
            **_thinking_totals(llm_calls),
            "usage_missing_calls": _missing_usage(llm_calls),
            "per_node": {
                node: {
                    "llm_calls": len(calls),
                    "retries": sum(call.retry for call in calls),
                    "input_tokens": _llm_total(calls, "input_tokens"),
                    "output_tokens": _llm_total(calls, "output_tokens"),
                    **_thinking_totals(calls),
                    "usage_missing_calls": _missing_usage(calls),
                }
                for node, calls in sorted(by_node.items())
            },
            "embedding_calls": len(embedding_calls),
            "embedding_retries": sum(call.retry for call in embedding_calls),
            "embedding_input_tokens": _token_total([call.input_tokens for call in embedding_calls]),
        }


def _missing_usage(calls: list[_LLMCall]) -> int:
    return sum(call.responded and call.input_tokens is None for call in calls)


def _thinking_totals(calls: list[_LLMCall]) -> dict[str, int | None]:
    """Sum the reported thinking tokens; null, not zero, when no call reported any."""
    reported = [call.thinking_tokens for call in calls if call.thinking_tokens is not None]
    return {
        "thinking_tokens": sum(reported) if reported else None,
        "thinking_tokens_reported_calls": len(reported),
    }


def _llm_total(calls: list[_LLMCall], field: str) -> int | None:
    # Attempts that returned no response are not billed, so they count as 0 tokens.
    values = [getattr(call, field) for call in calls if call.responded]
    return _token_total(values)


def _token_total(values: list[int | None]) -> int | None:
    if not values:
        return 0
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def aggregate_usage(usages: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-question snapshots without turning unknown token usage into zero."""
    per_node: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for usage in usages:
        for node, values in usage.get("per_node", {}).items():
            per_node[node].append(values)

    def token_sum(key: str, rows: list[dict[str, Any]], calls_key: str) -> int | None:
        if not rows:
            return 0
        if any(row.get(calls_key, 0) and row.get(key) is None for row in rows):
            return None
        return sum(row.get(key) or 0 for row in rows)

    def thinking_sum(rows: list[dict[str, Any]]) -> dict[str, int | None]:
        reported = [
            row["thinking_tokens"] for row in rows if row.get("thinking_tokens") is not None
        ]
        return {
            "thinking_tokens": sum(reported) if reported else None,
            "thinking_tokens_reported_calls": sum(
                row.get("thinking_tokens_reported_calls", 0) for row in rows
            ),
        }

    return {
        **{key: sum(usage.get(key, 0) for usage in usages) for key in SUMMARY_COUNTS},
        "llm_calls": sum(usage.get("llm_calls", 0) for usage in usages),
        "retries": sum(usage.get("retries", 0) for usage in usages),
        "language_retries": sum(usage.get("language_retries", 0) for usage in usages),
        "usage_missing_calls": sum(usage.get("usage_missing_calls", 0) for usage in usages),
        "input_tokens": token_sum("input_tokens", usages, "llm_calls"),
        "output_tokens": token_sum("output_tokens", usages, "llm_calls"),
        **thinking_sum(usages),
        "per_node": {
            node: {
                "llm_calls": sum(row.get("llm_calls", 0) for row in rows),
                "retries": sum(row.get("retries", 0) for row in rows),
                "usage_missing_calls": sum(row.get("usage_missing_calls", 0) for row in rows),
                "input_tokens": token_sum("input_tokens", rows, "llm_calls"),
                "output_tokens": token_sum("output_tokens", rows, "llm_calls"),
                **thinking_sum(rows),
            }
            for node, rows in sorted(per_node.items())
        },
        "embedding_calls": sum(usage.get("embedding_calls", 0) for usage in usages),
        "embedding_retries": sum(usage.get("embedding_retries", 0) for usage in usages),
        "embedding_input_tokens": token_sum(
            "embedding_input_tokens",
            usages,
            "embedding_calls",
        ),
    }


def add_summary_counts(usage: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Attach this turn's summarize outcomes without retaining counts from earlier turns."""
    counts = {
        key: result.get(key, 0) if result.get("intent") == "summarize" else 0
        for key in SUMMARY_COUNTS
    }
    answered = result.get("intent") in ("qa", "analysis")
    counts["language_retries"] = result.get("language_retries", 0) if answered else 0
    return {**usage, **counts}


def record_retry_attempt() -> None:
    """Record a retry in the tracker active for the current model or embedding call."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record_retry()


def record_llm_usage(
    input_tokens: int | None, output_tokens: int | None, thinking_tokens: int | None = None
) -> None:
    """Record provider-reported LLM usage when a tracked graph call is active."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record_llm_usage(input_tokens, output_tokens, thinking_tokens)


def record_embedding_usage(input_tokens: int | None) -> None:
    """Record provider-reported embedding usage when a tracked graph call is active."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record_embedding_usage(input_tokens)


@contextmanager
def embedding_call() -> Iterator[None]:
    """Count one embedding API attempt when usage tracking is active."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is None:
        yield
    else:
        with tracker.embedding_call():
            yield


class UsageTrackingLLM:
    """Attribute calls through an LLM service to the node named by its task prompt."""

    def __init__(self, llm: LLMService) -> None:
        self._llm = llm

    def invoke(self, prompt: str) -> str:
        """Record one node-attributed call before delegating to the wrapped LLM."""
        tracker = _ACTIVE_TRACKER.get()
        if tracker is None:
            return self._llm.invoke(prompt)
        match = _TASK_RE.search(prompt)
        task = match.group(1) if match else "unknown"
        node = _TASK_NODES.get(task, task)
        with tracker.llm_call(node):
            return self._llm.invoke(prompt)
