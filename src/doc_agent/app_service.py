import logging
import threading
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from doc_agent.config import Settings
from doc_agent.graph import build_graph
from doc_agent.services.base import LLMService
from doc_agent.services.container import (
    Services,
    _make_llm,
    available_chat_providers,
    build_services,
    select_chat_settings,
)
from doc_agent.services.errors import (
    DemoModeError,
    DocumentTooLargeError,
    ProviderAccessError,
    ProviderRequestError,
    UnsupportedDocumentTypeError,
    UsageLimitError,
    ensure_request_deadline,
    request_deadline,
)
from doc_agent.services.ingestion import LOADERS, ingest_file, unsupported_type_message
from doc_agent.services.pricing import attach_costs
from doc_agent.services.uploads import (
    CLEANUP_FAILED,
    EARLIER_COPY_KEPT,
    NOTHING_SAVED,
    UploadProgress,
    friendly_upload_error,
    log_failed_upload,
    track_upload,
    upload_stage,
)
from doc_agent.services.usage import SUMMARY_COUNTS, UsageTracker, add_summary_counts

logger = logging.getLogger(__name__)

DEMO_READ_ONLY = "Uploading and deleting documents is turned off in this public demo."
DEMO_UPLOADS_NEED_PASSWORD = (
    "DOC_AGENT_DEMO_ALLOW_UPLOADS is ignored because DOC_AGENT_APP_PASSWORD is not set: "
    "uploads stay turned off."
)
DEMO_SWITCH_NEEDS_PASSWORD = (
    "DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH is ignored because DOC_AGENT_APP_PASSWORD is not set: "
    "visitors cannot choose the model."
)
DEMO_SEED_PROTECTED = "The sample documents cannot be replaced or deleted."
DEMO_NOT_READY = "The demo is not ready yet: its sample documents have not been loaded."
DEMO_UPLOAD_FIRST = (
    "There are no documents yet. Upload one in the sidebar to start asking questions."
)
DEMO_SESSION_ONLY = (
    "The public demo shows each visitor only their own conversations. "
    "Please start a new conversation."
)
# Saves a store query per page view; uploads and deletions reset it.
_DEMO_DOCUMENTS_TTL_S = 60.0


class _DeadlineAwareLLM:
    def __init__(self, llm: LLMService) -> None:
        self._llm = llm

    def invoke(self, prompt: str) -> str:
        ensure_request_deadline()
        try:
            answer = self._llm.invoke(prompt)
        except ProviderAccessError as error:
            raise ProviderRequestError(str(error)) from error
        ensure_request_deadline()
        return answer


class DocAgentApp:
    """Application facade for document ingestion, graph chats and conversation storage."""

    def __init__(self, services: Services, settings: Settings) -> None:
        if settings.max_upload_mb < 1:
            raise ValueError("max_upload_mb must be at least 1")
        if settings.chat_timeout_s <= 0 or settings.summarize_timeout_s <= 0:
            raise ValueError("chat and summarize timeouts must be positive")
        self._services = services
        self._settings = settings
        if settings.demo_mode and services.limiter is None:
            raise ValueError("demo mode needs services built with a usage limiter")
        self._limiter = services.limiter if settings.demo_mode else None
        if settings.demo_uploads_need_password:
            logger.warning(DEMO_UPLOADS_NEED_PASSWORD)
        if settings.demo_model_switch_needs_password:
            logger.warning(DEMO_SWITCH_NEEDS_PASSWORD)
        self._demo_lock = threading.Lock()
        # Held for a whole upload or deletion, so that simultaneous uploads cannot pass the cap.
        self._demo_change_lock = threading.Lock()
        self._thread_owners: dict[str, str] = {}
        self._demo_documents: list[str] = []
        self._demo_documents_until = 0.0
        self._graph = build_graph(
            replace(services, llm=_DeadlineAwareLLM(services.llm), limiter=self._limiter),
            settings,
        )

    def _owns_thread(self, thread_id: str, session_id: str | None) -> bool:
        with self._demo_lock:
            return session_id is not None and self._thread_owners.get(thread_id) == session_id

    def _claim_thread(self, thread_id: str, session_id: str) -> None:
        """Tie a new thread to a session; threads saved before a restart cannot be claimed."""
        with self._demo_lock:
            owner = self._thread_owners.get(thread_id)
            if owner is None and self._load_thread(thread_id) is None:
                owner = self._thread_owners[thread_id] = session_id
            if owner != session_id:
                raise DemoModeError(DEMO_SESSION_ONLY)

    @property
    def max_upload_bytes(self) -> int:
        """Return the maximum accepted upload size in bytes."""
        return self._settings.upload_limit_mb * 1024 * 1024

    def _check_demo_change(self, unlocked_session: str | None) -> None:
        if not (self._settings.demo_uploads_enabled and unlocked_session):
            raise DemoModeError(DEMO_READ_ONLY)

    def _check_demo_document(self, source: str) -> None:
        if self._settings.is_seed_document(source):
            raise DemoModeError(DEMO_SEED_PROTECTED)

    def _check_demo_upload_count(self, source: str) -> bool:
        """Refuse a new document once the cap is reached; return whether one is being replaced."""
        uploaded = [
            name
            for name in self._services.store.sources()
            if not self._settings.is_seed_document(name)
        ]
        limit = self._settings.demo_max_uploaded_documents
        if source not in uploaded and len(uploaded) >= limit:
            raise UsageLimitError(
                f"The demo already holds its limit of {limit} uploaded documents. "
                "Delete one of them first."
            )
        return source in uploaded

    def upload_document(
        self, filename: str, content: bytes, unlocked_session: str | None = None
    ) -> dict[str, str | int]:
        """Validate, chunk and store an uploaded document.

        Demo mode requires `unlocked_session`, the session of a visitor who entered the password,
        and counts each upload as one request against the usage limits.
        """
        source = Path(filename.replace("\\", "/")).name
        with track_upload() as progress:
            try:
                return self._accept_upload(source, content, unlocked_session, progress)
            except Exception as error:
                log_failed_upload(error, progress, source, len(content))
                raise

    def _accept_upload(
        self, source: str, content: bytes, unlocked_session: str | None, progress: UploadProgress
    ) -> dict[str, str | int]:
        demo = self._settings.demo_mode
        if demo:
            self._check_demo_change(unlocked_session)
        if not source or source in {".", ".."}:
            raise ValueError("a filename is required")
        suffix = Path(source).suffix.lower()
        if suffix not in LOADERS:
            raise UnsupportedDocumentTypeError(unsupported_type_message(suffix))
        if len(content) > self.max_upload_bytes:
            raise DocumentTooLargeError(
                f"file exceeds the {self._settings.upload_limit_mb} MB upload limit"
            )
        if not demo:
            return self._ingest_upload(source, content)
        self._check_demo_document(source)
        note = NOTHING_SAVED
        try:
            with self._demo_change_lock:
                upload_stage("store")
                replacing = self._check_demo_upload_count(source)
                upload_stage("read")
                timeout_s = self._settings.demo_upload_timeout_seconds
                with self._limiter.request(unlocked_session):
                    try:
                        with request_deadline(timeout_s, timeout_s):
                            return self._ingest_upload(source, content)
                    except Exception:
                        note = self._undo_upload(source, replacing, progress.stage)
                        raise
                    finally:
                        self._forget_demo_documents()
        except Exception as error:
            types = ", ".join(sorted(LOADERS))
            friendly = friendly_upload_error(error, progress.stage, types, note)
            if friendly is error:
                raise
            raise friendly from error

    def _undo_upload(self, source: str, replacing: bool, stage: str) -> str:
        """Remove what a failed upload left in the store, and describe the outcome."""
        if replacing:
            # Stores replace a document in one step, so its earlier copy is still complete.
            return EARLIER_COPY_KEPT
        if stage in {"embed", "store"}:
            try:
                self._services.store.delete(source)
            except Exception as error:
                logger.error("upload cleanup failed: error=%s", type(error).__name__)
                return CLEANUP_FAILED
        return NOTHING_SAVED

    def _ingest_upload(self, source: str, content: bytes) -> dict[str, str | int]:
        with TemporaryDirectory() as directory:
            path = Path(directory) / source
            path.write_bytes(content)
            chunks = ingest_file(
                path,
                self._services.store,
                self._settings.summarize_chunk_size or self._settings.chunk_size,
                self._settings.chunk_overlap,
                source=source,
                max_upload_mb=self._settings.upload_limit_mb,
                max_table_rows=self._settings.max_table_rows,
                max_table_cells=self._settings.max_table_cells,
                include_hidden_sheets=self._settings.include_hidden_sheets,
            )
        return {"source": source, "chunks": chunks}

    def list_documents(self) -> list[str]:
        """Return the source names currently present in the vector store."""
        if not self._settings.demo_mode:
            return self._services.store.sources()
        with self._demo_lock:
            if not self._demo_documents or time.monotonic() >= self._demo_documents_until:
                self._demo_documents = self._services.store.sources()
                self._demo_documents_until = time.monotonic() + _DEMO_DOCUMENTS_TTL_S
            return list(self._demo_documents)

    def _forget_demo_documents(self) -> None:
        with self._demo_lock:
            self._demo_documents = []

    def delete_document(self, source: str, unlocked_session: str | None = None) -> int:
        """Remove a source and return the number of deleted chunks.

        Demo mode requires `unlocked_session` and never deletes a pre-loaded document.
        """
        if not self._settings.demo_mode:
            return self._services.store.delete(source)
        self._check_demo_change(unlocked_session)
        self._check_demo_document(source)
        with self._demo_change_lock:
            try:
                return self._services.store.delete(source)
            finally:
                self._forget_demo_documents()

    def list_providers(self, unlocked_session: str | None = None) -> list[dict[str, str]]:
        """Return configured chat provider choices without exposing credentials."""
        return available_chat_providers(self._settings, unlocked=bool(unlocked_session))

    def chat(
        self,
        thread_id: str,
        message: str,
        provider: str | None = None,
        model: str | None = None,
        session_id: str | None = None,
        unlocked_session: str | None = None,
    ) -> dict[str, Any]:
        """Run one graph turn and return its answer, citations and measured usage.

        Demo mode requires the visitor's `session_id` and enforces the usage limits. Choosing
        another provider there also requires `unlocked_session`, as uploads do.
        """
        if not thread_id.strip():
            raise ValueError("thread_id must not be empty")
        if not message.strip():
            raise ValueError("message must not be empty")
        selected = select_chat_settings(
            self._settings, provider, model, unlocked=bool(unlocked_session)
        )
        if self._limiter is None:
            return self._run_turn(thread_id, message, selected)
        if not session_id:
            raise DemoModeError(DEMO_SESSION_ONLY)
        if len(message) > self._settings.max_question_chars:
            raise UsageLimitError(
                f"Please keep questions under {self._settings.max_question_chars} characters."
            )
        if not self.list_documents():
            raise DemoModeError(
                DEMO_UPLOAD_FIRST if self._settings.demo_uploads_enabled else DEMO_NOT_READY
            )
        with self._limiter.request(session_id):
            self._claim_thread(thread_id, session_id)
            return self._run_turn(thread_id, message, selected)

    def _run_turn(self, thread_id: str, message: str, selected: Settings) -> dict[str, Any]:
        model_name = (
            selected.anthropic_model if selected.llm_provider == "anthropic" else selected.llm_model
        )
        llm = self._services.llm if selected == self._settings else _make_llm(selected)
        graph = (
            self._graph
            if selected == self._settings
            else build_graph(
                replace(self._services, llm=_DeadlineAwareLLM(llm), limiter=self._limiter),
                selected,
                checkpointer=self._graph.checkpointer,
            )
        )
        config = {
            "configurable": {"thread_id": thread_id},
            "metadata": {"provider": selected.llm_provider, "model": model_name},
        }
        tracker = UsageTracker()
        start = time.perf_counter()
        with (
            tracker.activate(),
            request_deadline(self._settings.chat_timeout_s, self._settings.summarize_timeout_s),
        ):
            result = graph.invoke({"messages": [("user", message)]}, config)
        usage = attach_costs(
            add_summary_counts(tracker.snapshot(), result),
            selected.llm_provider,
            model_name,
            embedding_provider=self._settings.embedding_provider,
            embedding_model=self._settings.embedding_model,
        )
        usage["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return {
            "intent": result["intent"],
            "answer": result["answer"],
            "sources": result.get("sources") or [],
            "provider": selected.llm_provider,
            "model": model_name,
            "usage": usage,
            **{key: usage[key] for key in SUMMARY_COUNTS},
        }

    def list_threads(self) -> list[dict[str, str | None]]:
        """List saved conversations, most recently updated first; never in demo mode."""
        if self._settings.demo_mode:
            raise DemoModeError(DEMO_SESSION_ONLY)
        thread_ids = {
            checkpoint.config["configurable"]["thread_id"]
            for checkpoint in self._graph.checkpointer.list(None)
        }
        threads = [
            thread for thread_id in thread_ids if (thread := self.get_thread(thread_id)) is not None
        ]
        return sorted(threads, key=lambda thread: thread["updated_at"] or "", reverse=True)

    def get_thread(self, thread_id: str, session_id: str | None = None) -> dict[str, Any] | None:
        """Return a saved conversation, or None when it has no messages.

        In demo mode a conversation belonging to another session looks like a missing one.
        """
        if self._settings.demo_mode and not self._owns_thread(thread_id, session_id):
            return None
        return self._load_thread(thread_id)

    def _load_thread(self, thread_id: str) -> dict[str, Any] | None:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self._graph.get_state(config)
        messages = snapshot.values.get("messages") or []
        if not messages:
            return None

        title = next(
            (message.content for message in messages if isinstance(message, HumanMessage)), ""
        )
        serialized_messages = [
            {
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": message.content
                if isinstance(message, (HumanMessage, AIMessage))
                and isinstance(message.content, str)
                else str(message.content),
                "provider": message.additional_kwargs.get("provider"),
                "model": message.additional_kwargs.get("model"),
            }
            for message in messages
            if isinstance(message, (HumanMessage, AIMessage))
        ]
        return {
            "thread_id": thread_id,
            "title": title if isinstance(title, str) else str(title),
            "updated_at": snapshot.created_at,
            "messages": serialized_messages,
        }

    def delete_thread(self, thread_id: str, session_id: str | None = None) -> bool:
        """Delete a saved conversation and report whether it existed."""
        if self.get_thread(thread_id, session_id) is None:
            return False
        self._graph.checkpointer.delete_thread(thread_id)
        return True

    def close(self) -> None:
        """Close the backing checkpointer connection when it owns one."""
        connection = getattr(self._graph.checkpointer, "conn", None)
        if connection is not None:
            connection.close()


# One facade per configuration for the whole process, so the demo limits cover every visitor.
# Not `st.cache_resource`: any visitor's browser can ask Streamlit to clear its caches, which
# would reset the limits.
_shared_apps: dict[Settings, DocAgentApp] = {}
_shared_apps_lock = threading.Lock()


def shared_app(settings: Settings) -> DocAgentApp:
    """Return the process-wide facade for these settings, building it on first use."""
    with _shared_apps_lock:
        if settings not in _shared_apps:
            _shared_apps[settings] = DocAgentApp(build_services(settings), settings)
        return _shared_apps[settings]
