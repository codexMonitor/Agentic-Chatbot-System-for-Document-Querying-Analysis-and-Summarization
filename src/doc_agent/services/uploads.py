"""Progress tracking, visitor-facing messages and the log line for document uploads."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from doc_agent.services.errors import (
    DemoModeError,
    DocumentTooLargeError,
    LLMError,
    RequestDeadlineExceeded,
    UnsupportedDocumentTypeError,
    UploadError,
    UsageLimitError,
    mask_secrets,
)

logger = logging.getLogger(__name__)

TOO_SLOW = "Processing the document took too long. Try again later or use a smaller one."
RATE_LIMITED = (
    "The embedding service has reached its rate limit. Please try again in a minute; if that does "
    "not help, the quota for today may be used up."
)
EMBEDDING_UNAVAILABLE = (
    "The embedding service could not process the document. Please try again later."
)
READER_UNAVAILABLE = "This server cannot read that type of file right now."
UNREADABLE = (
    "The file could not be read. It may be damaged, password-protected, a scan without selectable "
    "text, or a table with too many rows. Supported types: {types}."
)
STORE_UNAVAILABLE = "The document store is unavailable right now. Please try again later."
NOTHING_SAVED = "Nothing was saved."
EARLIER_COPY_KEPT = "The copy uploaded earlier was not removed."
CLEANUP_FAILED = "If the document appears in the list, please delete it: it may be incomplete."

# Already written for visitors, so they are shown unchanged.
_USER_FACING = (
    DemoModeError,
    UsageLimitError,
    DocumentTooLargeError,
    UnsupportedDocumentTypeError,
)
_MAX_LOGGED_NAME = 120


@dataclass
class UploadProgress:
    """How far an upload got: the stage is read, chunk, embed or store."""

    stage: str = "read"
    chunks: int | None = None


_PROGRESS: ContextVar[UploadProgress | None] = ContextVar("doc_agent_upload", default=None)


@contextmanager
def track_upload() -> Iterator[UploadProgress]:
    """Collect the progress reported by `upload_stage` inside this block."""
    progress = UploadProgress()
    token = _PROGRESS.set(progress)
    try:
        yield progress
    finally:
        _PROGRESS.reset(token)


def upload_stage(stage: str, chunks: int | None = None) -> None:
    """Report the stage that starts now; does nothing outside `track_upload`."""
    progress = _PROGRESS.get()
    if progress is None:
        return
    progress.stage = stage
    if chunks is not None:
        progress.chunks = chunks


def friendly_upload_error(error: Exception, stage: str, types: str, note: str) -> Exception:
    """Return the error to show a visitor; its message never quotes the original exception."""
    if isinstance(error, _USER_FACING):
        return error
    if isinstance(error, RequestDeadlineExceeded):
        message = TOO_SLOW
    elif isinstance(error, LLMError):
        if "Timeout" in type(error.__cause__).__name__:
            message = TOO_SLOW
        else:
            message = RATE_LIMITED if error.retryable else EMBEDDING_UNAVAILABLE
    elif stage == "store":
        message = STORE_UNAVAILABLE
    elif stage == "embed":
        message = EMBEDDING_UNAVAILABLE
    elif isinstance(error, ImportError):
        message = READER_UNAVAILABLE
    else:
        message = UNREADABLE.format(types=types)
    return UploadError(f"{message} {note}")


def log_failed_upload(error: Exception, progress: UploadProgress, filename: str, size: int) -> None:
    """Log one line of facts; never the exception message, which can hold keys or file content."""
    if isinstance(error, UploadError) and error.__cause__ is not None:
        error = error.__cause__
    cause = error.__cause__
    logger.error(
        "upload failed: error=%s cause=%s stage=%s file=%s bytes=%d chunks=%s",
        type(error).__name__,
        type(cause).__name__ if cause is not None else "none",
        progress.stage,
        # JSON quoting keeps a file name containing line breaks on one line.
        json.dumps(mask_secrets(filename)[:_MAX_LOGGED_NAME], ensure_ascii=False),
        size,
        "unknown" if progress.chunks is None else progress.chunks,
    )
