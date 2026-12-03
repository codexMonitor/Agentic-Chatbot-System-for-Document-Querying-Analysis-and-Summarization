from collections.abc import Callable

from doc_agent.nodes._utils import answer_with_sources, guard_llm_errors, question_text, reply
from doc_agent.prompts import ANALYSIS
from doc_agent.services.base import LLMService, VectorStore
from doc_agent.state import AgentState


def make_analysis(llm: LLMService, store: VectorStore, k: int = 8) -> Callable[[AgentState], dict]:
    """Create a node that analyzes retrieved or fallback document chunks."""

    def run(state: AgentState) -> dict:
        question = question_text(state)
        chunks = store.search(question, k) or store.all_chunks()[:k]
        if not chunks:
            return reply(
                "No documents have been ingested yet.",
                context=[],
                sources=[],
                language_retries=0,
            )
        return answer_with_sources(llm, ANALYSIS, question, chunks, "analysis")

    return guard_llm_errors("analysis", run)
