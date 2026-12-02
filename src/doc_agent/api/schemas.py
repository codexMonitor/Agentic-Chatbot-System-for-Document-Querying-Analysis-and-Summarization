from typing import Any

from pydantic import BaseModel, Field, field_validator


class UploadDocumentResponse(BaseModel):
    """Result of ingesting one uploaded document."""

    source: str
    chunks: int


class DocumentListResponse(BaseModel):
    """Names of documents currently stored by the application."""

    documents: list[str]


class DeleteDocumentResponse(BaseModel):
    """Number of chunks removed with a document."""

    removed: int


class ChatRequest(BaseModel):
    """Question submitted to a conversation, with optional provider selection."""

    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    provider: str | None = None
    model: str | None = None

    @field_validator("thread_id", "message")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        """Reject whitespace-only thread IDs and questions."""
        if not value.strip():
            raise ValueError("must not be empty")
        return value


class SourceReference(BaseModel):
    """Citation metadata for a retrieved document chunk."""

    n: int
    source: str
    position: int


class ChatResponse(BaseModel):
    """Assistant answer and optional usage details for the completed request."""

    intent: str
    answer: str
    sources: list[SourceReference]
    provider: str
    model: str
    usage: dict[str, Any] | None = None
    failed_chunks: int = 0
    recovered_chunks: int = 0
    failed_merges: int = 0


class ProviderInfo(BaseModel):
    """Configured provider and its selected chat model."""

    provider: str
    model: str


class ProviderListResponse(BaseModel):
    """Available chat provider choices."""

    providers: list[ProviderInfo]


class HealthResponse(BaseModel):
    """Service health status."""

    status: str


class ThreadSummary(BaseModel):
    """Conversation identifier, display title and latest update time."""

    thread_id: str
    title: str
    updated_at: str | None


class ThreadListResponse(BaseModel):
    """Conversation summaries in most-recent-first order."""

    threads: list[ThreadSummary]


class ThreadMessage(BaseModel):
    """One user or assistant message in conversation history."""

    role: str
    content: str
    provider: str | None = None
    model: str | None = None


class ThreadDetail(ThreadSummary):
    """Conversation summary with its serialized messages."""

    messages: list[ThreadMessage]


class DeleteThreadResponse(BaseModel):
    """Outcome of a conversation deletion request."""

    thread_id: str
    deleted: bool
