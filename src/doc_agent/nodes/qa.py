from collections.abc import Callable

from doc_agent.nodes._utils import answer_with_sources, guard_llm_errors, question_text, reply
from doc_agent.prompts import QA
from doc_agent.services.base import LLMService, VectorStore
from doc_agent.state import AgentState


def make_qa(llm: LLMService, store: VectorStore, k: int = 4) -> Callable[[AgentState], dict]:
    """Create a node that answers questions from retrieved chunks."""

    def run(state: AgentState) -> dict:
        question = question_text(state)
        chunks = store.search(question, k)
        if not chunks:
            return reply(
                "I couldn't find anything relevant in the ingested documents.",
                context=[],
                sources=[],
                language_retries=0,
            )
        return answer_with_sources(llm, QA, question, chunks, "qa")

    return guard_llm_errors("qa", run)
