import logging
import re
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage

from doc_agent.nodes._language import answer_instruction, detect_language, wrong_language
from doc_agent.services.base import Chunk, LLMService
from doc_agent.services.errors import LLMError, RequestDeadlineExceeded
from doc_agent.state import AgentState

logger = logging.getLogger(__name__)

LLM_UNAVAILABLE = "The language model is unavailable. Please try again."
SUMMARIZE_TIMEOUT = (
    "The document may be too long to summarize within the time limit. Please try again later."
)
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def guard_llm_errors(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Turn an `LLMError` that survived the retries into a friendly reply instead of a crash."""

    def run(state: AgentState) -> dict:
        try:
            return fn(state)
        except LLMError as error:
            logger.warning("node=%s failed: %s", name, type(error).__name__)
            message = (
                SUMMARIZE_TIMEOUT
                if name == "summarize"
                and isinstance(error, RequestDeadlineExceeded)
                and error.intent == "summarize"
                else LLM_UNAVAILABLE
            )
            return reply(message, context=[], sources=[])

    return run


def timed(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Wrap a node so each run logs `node=<name> duration_ms=<n>`; the return value is unchanged."""

    def run(state: AgentState) -> dict:
        start = time.perf_counter()
        try:
            return fn(state)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000)
            logger.info("node=%s duration_ms=%d", name, duration_ms)

    return run


def last_user_text(state: AgentState) -> str:
    """Return the latest message content as text, or an empty string."""
    messages = state.get("messages") or []
    if not messages:
        return ""
    content = messages[-1].content
    return content if isinstance(content, str) else str(content)


def question_text(state: AgentState) -> str:
    """The question to act on: the rewritten standalone one if present, else the last message."""
    return state.get("standalone_question") or last_user_text(state)


def check_citations(answer: str, n_sources: int) -> list[int]:
    """Return each cited source number that falls outside the available 1-based source range."""
    if n_sources < 0:
        raise ValueError("n_sources must not be negative")
    return [
        number
        for match in _CITATION_PATTERN.finditer(answer)
        if not 1 <= (number := int(match.group(1))) <= n_sources
    ]


def warn_invalid_citations(answer: str, n_sources: int, node: str) -> None:
    """Log any source numbers in an answer that fall outside the available range."""
    invalid = check_citations(answer, n_sources)
    if invalid:
        logger.warning(
            "node=%s returned invalid citations=%s (source count=%d)", node, invalid, n_sources
        )


def reply(answer: str, **extra: Any) -> dict[str, Any]:
    """Build the common state update for a user-facing assistant answer."""
    return {"messages": [AIMessage(content=answer)], "answer": answer, **extra}


def format_context(chunks: list[Chunk]) -> str:
    """Format retrieved chunks with their numbered source and position labels."""
    return "\n\n".join(
        f"[{i}] ({chunk.source}#{chunk.position}) {chunk.text}"
        for i, chunk in enumerate(chunks, start=1)
    )


def answer_with_sources(
    llm: LLMService, prompt: str, question: str, chunks: list[Chunk], node: str
) -> dict:
    """Generate an answer in the question's language and attach the numbered sources.

    If the answer is clearly in another language, ask once more with the same prompt. The second
    answer is returned either way; a persistent mismatch logs only the node name.
    """
    language = detect_language(question)
    full_prompt = prompt.format(
        context=format_context(chunks),
        question=question,
        language_instruction=answer_instruction(language),
    )
    answer = llm.invoke(full_prompt)
    language_retries = 0
    if wrong_language(answer, language):
        language_retries = 1
        answer = llm.invoke(full_prompt)
        if wrong_language(answer, language):
            logger.warning("node=%s answer language still differs after retry", node)
    warn_invalid_citations(answer, len(chunks), node)
    return reply(
        answer,
        context=chunks,
        sources=source_refs(chunks),
        language_retries=language_retries,
    )


def source_refs(chunks: list[Chunk]) -> list[dict]:
    """Numbering matches `format_context`, so `[n]` in an answer maps to `sources[n - 1]`."""
    refs = []
    for i, chunk in enumerate(chunks, start=1):
        citation = next(
            (
                line[len("Citation: ") :]
                for line in chunk.text.splitlines()
                if line.startswith("Citation: ")
            ),
            chunk.source,
        )
        refs.append({"n": i, "source": citation, "position": chunk.position})
    return refs
