from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Chunk:
    """Text segment with its source name and zero-based position."""

    text: str
    source: str  # file name
    position: int  # 0-based index of the chunk within its source


class LLMService(Protocol):
    """Provider-neutral interface for generating one text response."""

    def invoke(self, prompt: str) -> str:
        """Generate a response from a formatted task prompt."""
        ...


class Embedder(Protocol):
    """Provider-neutral interface for embedding batches of text."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each input text."""
        ...


class SummaryBudget(Protocol):
    """Provider-neutral check made before a summary spends any LLM calls."""

    def start_summary(self) -> str | None:
        """Count one summary, or return a user-facing refusal when none is left."""
        ...


class VectorStore(Protocol):
    """Storage interface for document chunks and their embeddings."""

    def add(self, source: str, chunks: list[str]) -> None:
        """Replace a source's stored chunks."""
        ...

    def delete(self, source: str) -> int:
        """Delete a source and return its removed chunk count."""
        ...

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        """Return up to k relevant chunks in retrieval order."""
        ...

    def sources(self) -> list[str]:
        """Return sorted source names represented in the store."""
        ...

    def all_chunks(self) -> list[Chunk]:
        """Return every stored chunk in stable source and position order."""
        ...
