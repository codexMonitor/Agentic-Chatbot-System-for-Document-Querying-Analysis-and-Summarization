from collections.abc import Callable
from typing import Any

from doc_agent.nodes._language import answer_instruction, detect_language
from doc_agent.nodes._utils import guard_llm_errors, question_text, reply
from doc_agent.prompts import CHAT
from doc_agent.services.base import LLMService
from doc_agent.state import AgentState


def make_chat(llm: LLMService) -> Callable[[AgentState], dict[str, Any]]:
    """Answer greetings and assistant meta questions without retrieving documents."""

    def run(state: AgentState) -> dict:
        question = question_text(state)
        instruction = answer_instruction(detect_language(question))
        answer = llm.invoke(CHAT.format(question=question, language_instruction=instruction))
        return reply(answer, context=[], sources=[])

    return guard_llm_errors("chat", run)
