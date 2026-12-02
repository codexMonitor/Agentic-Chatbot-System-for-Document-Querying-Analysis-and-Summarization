"""Detect trailing bibliography and back matter so the summarizer can skip it."""

import re
from collections import defaultdict

from doc_agent.services.base import Chunk

_KEYWORDS = (
    r"references|bibliography|tài liệu tham khảo|acknowledge?ments?|extended data"
)
_HEADING = re.compile(
    rf"^[ \t]*(?:#{{1,6}}[ \t]*|\d{{1,2}}[.)]?[ \t]+)?(?:{_KEYWORDS})[ \t]*:?[ \t]*"
    r"(?:$|(?=\[\d{1,3}\]))",
    re.IGNORECASE | re.MULTILINE,
)
_CITATION_MARK = re.compile(r"\[\d{1,3}\]")
_DOI = re.compile(r"\b10\.\d{4,9}/\S+")
_URL = re.compile(r"https?://\S+")
_NUMBERED_AUTHOR = re.compile(
    r"^[ \t]*\d{1,3}[.)][ \t]+[^\W\d_][^\n]{0,60},[ \t]*[^\W\d_]\.", re.MULTILINE
)

_MIN_REFERENCE_CHUNKS = 2
_MIN_REFERENCE_SHARE = 0.5
_MIN_BODY_CHARS_BEFORE_HEADING = 80


def _looks_like_references(text: str) -> bool:
    marks = (
        len(_CITATION_MARK.findall(text))
        + len(_DOI.findall(text))
        + len(_URL.findall(text))
        + len(_NUMBERED_AUTHOR.findall(text))
    )
    return marks >= 3


def _back_matter_start(ordered: list[Chunk]) -> tuple[int, int] | None:
    """Return (chunk index, offset) of the earliest heading whose tail looks like references."""
    for index, chunk in enumerate(ordered):
        for match in _HEADING.finditer(chunk.text):
            tail = [chunk.text[match.start() :]] + [c.text for c in ordered[index + 1 :]]
            reference_like = sum(_looks_like_references(text) for text in tail)
            if (
                reference_like >= _MIN_REFERENCE_CHUNKS
                and reference_like / len(tail) >= _MIN_REFERENCE_SHARE
            ):
                return index, match.start()
    return None


def drop_back_matter(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
    """Drop each document's trailing references and back matter; return (kept, dropped count)."""
    by_source: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.source].append(chunk)
    dropped: set[int] = set()
    for source_chunks in by_source.values():
        ordered = sorted(source_chunks, key=lambda chunk: chunk.position)
        start = _back_matter_start(ordered)
        if start is None:
            continue
        index, offset = start
        keep_heading_chunk = (
            len(ordered[index].text[:offset].strip()) >= _MIN_BODY_CHARS_BEFORE_HEADING
        )
        first_dropped = index + 1 if keep_heading_chunk else index
        dropped.update(id(chunk) for chunk in ordered[first_dropped:])
    kept = [chunk for chunk in chunks if id(chunk) not in dropped]
    return kept, len(chunks) - len(kept)
