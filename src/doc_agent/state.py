from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

from doc_agent.services.base import Chunk

Intent = Literal["chat", "qa", "analysis", "summarize"]


class AgentState(TypedDict, total=False):
    """LangGraph state shared by routing, retrieval, generation and conversation memory."""

    messages: Annotated[list, add_messages]
    intent: Intent
    context: list[Chunk]
    sources: list[dict]
    standalone_question: str
    answer: str
    failed_chunks: int
    recovered_chunks: int
    failed_merges: int
    language_retries: int
