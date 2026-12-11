import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from doc_agent.config import Settings
from doc_agent.services.errors import UsageLimitError

BUSY = "The demo is busy right now. Please try again in a minute."
DAILY_LIMIT = (
    "The demo has reached its limit of questions for today. Please come back after midnight UTC."
)
SUMMARY_LIMIT = (
    "The demo has used all its summaries for today. You can still ask questions about the "
    "documents; summaries are available again after midnight UTC."
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UsageLimiter:
    """Thread-safe spend limits for the public demo, held in memory for the whole process."""

    def __init__(self, settings: Settings, now: Callable[[], datetime] = _utc_now) -> None:
        self._settings = settings
        self._now = now
        self._lock = threading.Lock()
        self._day = now().date()
        self._requests_today = 0
        self._summaries_today = 0
        self._active_requests = 0
        self._session_requests: Counter[str] = Counter()

    def _roll_day(self) -> None:
        today = self._now().date()
        if today != self._day:
            self._day = today
            self._requests_today = 0
            self._summaries_today = 0

    @contextmanager
    def request(self, session_id: str) -> Iterator[None]:
        """Count one chat request and hold a concurrency slot, or raise `UsageLimitError`."""
        with self._lock:
            self._roll_day()
            per_session = self._settings.max_requests_per_session
            if self._session_requests[session_id] >= per_session:
                raise UsageLimitError(
                    f"You have reached the demo limit of {per_session} questions per visit. "
                    "Thank you for trying it."
                )
            if self._requests_today >= self._settings.max_requests_per_day:
                raise UsageLimitError(DAILY_LIMIT)
            if self._active_requests >= self._settings.max_concurrent_requests:
                raise UsageLimitError(BUSY)
            self._session_requests[session_id] += 1
            self._requests_today += 1
            self._active_requests += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_requests -= 1

    def start_summary(self) -> str | None:
        """Count one summary; return a friendly refusal instead when today's budget is used up."""
        with self._lock:
            self._roll_day()
            if self._summaries_today >= self._settings.max_summaries_per_day:
                return SUMMARY_LIMIT
            self._summaries_today += 1
            return None
