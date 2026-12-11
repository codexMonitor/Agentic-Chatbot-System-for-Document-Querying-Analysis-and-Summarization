from __future__ import annotations

import hashlib
import hmac
import logging
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import quote, urlsplit

import httpx

from doc_agent.app_service import (
    DEMO_NOT_READY,
    DEMO_READ_ONLY,
    DEMO_UPLOAD_FIRST,
    DEMO_UPLOADS_NEED_PASSWORD,
    DocAgentApp,
    ProviderRequestError,
    shared_app,
)
from doc_agent.config import Settings, load_settings
from doc_agent.logging_config import configure_logging
from doc_agent.services import build_services
from doc_agent.services.errors import (
    DemoModeError,
    LLMError,
    UIClientError,
    UploadError,
    UsageLimitError,
    mask_secrets,
)
from doc_agent.services.ingestion import LOADERS

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = tuple(sorted(suffix.removeprefix(".") for suffix in LOADERS))


DEMO_UNAVAILABLE = "The demo is temporarily unavailable. Please try again later."
DEMO_UPLOADS_NOTICE = "Uploaded documents are visible to all visitors."


class Client(Protocol):
    """Operations required by the Streamlit interface in either transport mode."""

    def upload_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Upload document bytes and return ingestion metadata."""
        ...

    def list_documents(self) -> list[str]:
        """Return stored document source names."""
        ...

    def delete_document(self, source: str) -> int:
        """Delete a document and return its removed chunk count."""
        ...

    def chat(
        self, thread_id: str, message: str, provider: str | None = None, model: str | None = None
    ) -> dict[str, Any]:
        """Submit a message and return the assistant answer and metadata."""
        ...

    def list_providers(self) -> list[dict[str, str]]:
        """List providers available for new chat requests."""
        ...

    def list_threads(self) -> list[dict[str, Any]]:
        """List saved conversation summaries."""
        ...

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        """Load a saved conversation, raising when it does not exist."""
        ...

    def delete_thread(self, thread_id: str) -> bool:
        """Delete a saved conversation and report whether it existed."""
        ...


class HTTPClient:
    """HTTP implementation of the UI client contract."""

    def __init__(
        self,
        api_url: str,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        parsed_url = urlsplit(api_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("DOC_AGENT_API_URL must be an absolute HTTP or HTTPS URL")
        if timeout_s <= 0:
            raise ValueError("DOC_AGENT_UI_TIMEOUT_S must be positive")
        self._client = httpx.Client(
            base_url=api_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s),
            transport=transport,
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as error:
            raise UIClientError(
                "The request timed out while waiting for the document service. "
                "Long summaries can take several minutes; please retry."
            ) from error
        except httpx.ConnectError as error:
            raise UIClientError(
                "The document service is unavailable. Check that the API is running "
                "and that DOC_AGENT_API_URL is correct."
            ) from error
        except httpx.RequestError as error:
            raise UIClientError(
                "Could not reach the document service. Please try again."
            ) from error

        if not response.is_success:
            detail = ""
            try:
                body = response.json()
            except ValueError:
                body = {}
            if isinstance(body, dict) and isinstance(body.get("detail"), str):
                detail = body["detail"]
            if response.status_code >= 500:
                message = "The document service is unavailable. Please try again."
            elif response.status_code == 404:
                message = detail or "That document or conversation was not found."
            else:
                message = detail or (
                    f"The document service rejected the request ({response.status_code})."
                )
            raise UIClientError(message)

        try:
            result = response.json()
        except ValueError as error:
            raise UIClientError("The document service returned an invalid response.") from error
        if not isinstance(result, dict):
            raise UIClientError("The document service returned an invalid response.")
        return result

    def upload_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Upload document bytes to the application API."""
        return self._request(
            "POST",
            "/documents",
            files={"file": (filename, content, "application/octet-stream")},
        )

    def list_documents(self) -> list[str]:
        """Return source names from the application API."""
        return self._request("GET", "/documents")["documents"]

    def delete_document(self, source: str) -> int:
        """Delete a document through the application API."""
        result = self._request("DELETE", f"/documents/{quote(source, safe='')}")
        return result["removed"]

    def chat(
        self, thread_id: str, message: str, provider: str | None = None, model: str | None = None
    ) -> dict[str, Any]:
        """Send a question and optional provider choice to the application API."""
        payload = {"thread_id": thread_id, "message": message}
        if provider is not None:
            payload["provider"] = provider
        if model is not None:
            payload["model"] = model
        return self._request("POST", "/chat", json=payload)

    def list_providers(self) -> list[dict[str, str]]:
        """Return provider choices from the application API."""
        return self._request("GET", "/providers")["providers"]

    def list_threads(self) -> list[dict[str, Any]]:
        """Return saved conversation summaries from the application API."""
        return self._request("GET", "/threads")["threads"]

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        """Load a saved conversation from the application API."""
        return self._request("GET", f"/threads/{quote(thread_id, safe='')}")

    def delete_thread(self, thread_id: str) -> bool:
        """Delete a saved conversation through the application API."""
        return self._request("DELETE", f"/threads/{quote(thread_id, safe='')}")["deleted"]


class InProcessClient:
    """UI client that calls the application facade in the Streamlit process.

    A `session_id` marks a public demo visitor: it is passed to the calls that are isolated per
    session, and unexpected errors are hidden from the visitor. `unlocked` says that the visitor
    entered the password, which the facade requires for uploads, deletions and choosing the model.
    """

    def __init__(
        self, app: DocAgentApp, session_id: str | None = None, unlocked: bool = False
    ) -> None:
        self._app = app
        self._session_id = session_id
        self._session = {} if session_id is None else {"session_id": session_id}
        self._unlocked = {"unlocked_session": session_id} if unlocked and session_id else {}

    def _call(self, operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return operation(*args, **kwargs)
        except ProviderRequestError as error:
            if self._session_id is None:
                raise UIClientError(str(error)) from error
            # A key or billing problem: only the owner can act on it.
            logger.error("demo request failed: %s", mask_secrets(str(error)))
            raise UIClientError(DEMO_UNAVAILABLE) from error
        except (
            ValueError,
            DemoModeError,
            UsageLimitError,
            UploadError,
        ) as error:
            raise UIClientError(str(error)) from error
        except Exception as error:
            if self._session_id is None:
                raise
            # Only the type: the message could contain a visitor's question.
            logger.error("demo request failed: %s", type(error).__name__)
            raise UIClientError(DEMO_UNAVAILABLE) from error

    def upload_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Upload document bytes through the application facade."""
        return self._call(self._app.upload_document, filename, content, **self._unlocked)

    def list_documents(self) -> list[str]:
        """Return source names from the application facade."""
        return self._call(self._app.list_documents)

    def delete_document(self, source: str) -> int:
        """Delete a document through the application facade."""
        return self._call(self._app.delete_document, source, **self._unlocked)

    def chat(
        self, thread_id: str, message: str, provider: str | None = None, model: str | None = None
    ) -> dict[str, Any]:
        """Run a chat turn through the application facade."""
        session = {**self._session, **self._unlocked}
        if provider is None and model is None:
            return self._call(self._app.chat, thread_id, message, **session)
        return self._call(self._app.chat, thread_id, message, provider, model, **session)

    def list_providers(self) -> list[dict[str, str]]:
        """Return provider choices from the application facade."""
        return self._call(self._app.list_providers, **self._unlocked)

    def list_threads(self) -> list[dict[str, Any]]:
        """Return saved conversation summaries from the application facade."""
        return self._call(self._app.list_threads)

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        """Load a saved conversation or raise a UI-facing not-found error."""
        thread = self._call(self._app.get_thread, thread_id, **self._session)
        if thread is None:
            raise UIClientError("That conversation was not found.")
        return thread

    def delete_thread(self, thread_id: str) -> bool:
        """Delete a saved conversation through the application facade."""
        return self._call(self._app.delete_thread, thread_id, **self._session)


def create_client(settings: Settings | None = None, *, unlocked: bool = False) -> Client:
    """Create the configured embedded or HTTP UI client.

    `unlocked` says that a demo visitor has passed the password gate.
    """
    active_settings = settings or load_settings()
    if active_settings.ui_timeout_s <= active_settings.summarize_timeout_s:
        raise ValueError("DOC_AGENT_UI_TIMEOUT_S must be longer than DOC_AGENT_SUMMARIZE_TIMEOUT_S")
    if active_settings.demo_mode:
        if active_settings.ui_mode != "embedded":
            raise ValueError("DOC_AGENT_DEMO_MODE needs DOC_AGENT_MODE=embedded")
        return InProcessClient(
            shared_app(active_settings), session_id=str(uuid.uuid4()), unlocked=unlocked
        )
    if active_settings.ui_mode == "embedded":
        return InProcessClient(DocAgentApp(build_services(active_settings), active_settings))
    if active_settings.ui_mode == "http":
        return HTTPClient(active_settings.api_url, active_settings.ui_timeout_s)
    raise ValueError("DOC_AGENT_MODE must be 'http' or 'embedded'")


def _show_message(st: Any, message: dict[str, Any]) -> None:
    role = message["role"]
    with st.chat_message(role):
        if message.get("is_error"):
            st.warning(message["content"])
        else:
            st.markdown(message["content"])
        if role == "assistant" and message.get("provider"):
            st.caption(f"Model: {message['provider']} / {message.get('model') or 'default'}")
        usage = message.get("usage")
        if role == "assistant" and usage:
            cost = usage.get("estimated_cost_usd")
            llm_cost = usage.get("llm_estimated_cost_usd")
            if isinstance(cost, int | float):
                cost_text = f"${cost:.6f}"
            elif isinstance(llm_cost, int | float):
                # Gemini does not always report the tokens used for embeddings.
                cost_text = f"${llm_cost:.6f} (without embeddings)"
            else:
                cost_text = "unavailable"
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            tokens_text = (
                f"{input_tokens} input / {output_tokens} output"
                if input_tokens is not None and output_tokens is not None
                else "unavailable"
            )
            with st.expander("Details", expanded=False):
                st.caption(
                    f"LLM calls: {usage.get('llm_calls', 0)} · Tokens: {tokens_text} · "
                    f"Estimated cost: {cost_text} · "
                    f"Latency: {usage.get('latency_ms', 'unavailable')} ms"
                )
                if any(
                    usage.get(key, 0)
                    for key in ("failed_chunks", "recovered_chunks", "failed_merges")
                ):
                    st.caption(
                        f"Unprocessed parts: {usage.get('failed_chunks', 0)} · "
                        f"Recovered parts: {usage.get('recovered_chunks', 0)} · "
                        f"Merge fallbacks: {usage.get('failed_merges', 0)}"
                    )
        sources = message.get("sources") or []
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.markdown(
                        f"[{source['n']}] **{source['source']}** (chunk {source['position']})"
                    )


def _format_thread_date(value: str | None) -> str:
    if not value:
        return "Date unavailable"
    try:
        return (
            datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d")
        )
    except ValueError:
        return value[:10]


def _password_gate(st: Any, password: str) -> None:
    """Stop the page until the visitor enters the configured password."""
    if st.session_state.get("_doc_agent_unlocked"):
        return
    with st.form("password"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
            st.session_state["_doc_agent_unlocked"] = True
            st.rerun()
        st.error("That password is not correct.")
    st.stop()


def _session_threads(client: Client, thread_ids: list[str]) -> list[dict[str, Any]]:
    """Load this demo session's own conversations, newest first, skipping unsaved ones."""
    threads = []
    for thread_id in reversed(thread_ids):
        try:
            threads.append(client.get_thread(thread_id))
        except UIClientError:
            continue
    return threads


def main(client: Client | None = None) -> None:
    """Render the Streamlit document assistant and handle user interactions."""
    import streamlit as st

    st.set_page_config(page_title="Document assistant", page_icon="📚")
    st.title("Document assistant")

    try:
        settings = load_settings()
        configure_logging(settings.log_level)
    except ValueError as error:
        st.error(f"Could not start the document assistant: {error} Check DOC_AGENT_* settings.")
        st.stop()

    demo = settings.demo_mode
    if demo:
        notice = settings.demo_notice
        st.caption(f"{notice} {DEMO_UPLOADS_NOTICE}" if settings.demo_uploads_enabled else notice)
    if settings.app_password:
        _password_gate(st, settings.app_password)

    if client is None and st.session_state.get("_doc_agent_client_settings") != settings:
        # First view, or the settings changed while this page was open: a client keeps the
        # settings it was built with, so an old one would enforce rules that no longer apply.
        # Its replacement does not know the open conversation, so that is closed as well.
        for key in ("_doc_agent_client", "active_thread_id", "chat_messages", "demo_thread_ids"):
            st.session_state.pop(key, None)
        try:
            st.session_state["_doc_agent_client"] = create_client(
                settings=settings,
                unlocked=bool(st.session_state.get("_doc_agent_unlocked")),
            )
            st.session_state["_doc_agent_client_settings"] = settings
        except UIClientError as error:
            st.error(
                f"Could not connect to the document service: {error} "
                "Check that the API is running and DOC_AGENT_API_URL is correct, "
                "or set DOC_AGENT_MODE=embedded."
            )
            st.stop()
        except (LLMError, ValueError) as error:
            st.error(
                f"Could not start the document assistant: {error} "
                "Check the provider and DOC_AGENT_* settings in .env."
            )
            st.stop()
        except Exception as error:
            if not demo:
                raise
            logger.error(
                "demo startup failed: %s: %s", type(error).__name__, mask_secrets(str(error))
            )
            st.error(DEMO_UNAVAILABLE)
            st.stop()
    if client is None:
        client = st.session_state["_doc_agent_client"]

    if "active_thread_id" not in st.session_state:
        st.session_state["active_thread_id"] = str(uuid.uuid4())
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if demo and "demo_thread_ids" not in st.session_state:
        st.session_state["demo_thread_ids"] = []

    with st.sidebar:
        st.header("Model")
        try:
            providers = client.list_providers()
        except UIClientError as error:
            st.error(str(error))
            providers = []
        if providers and demo and not settings.demo_model_switch_enabled:
            selected_provider = providers[0]["provider"]
            st.caption(f"{selected_provider} / {providers[0]['model'] or 'default'}")
        elif providers:
            names = [item["provider"] for item in providers]
            # In the demo, the owner's provider is the default.
            owned = demo and settings.llm_provider in names
            selected_provider = st.selectbox(
                "Chat provider",
                options=names,
                index=names.index(settings.llm_provider) if owned else 0,
                format_func=lambda name: next(
                    f"{item['provider']} / {item['model'] or 'default'}"
                    for item in providers
                    if item["provider"] == name
                ),
            )
        else:
            selected_provider = None
            st.warning("No chat provider is configured.")
        st.divider()
        st.header("Conversations")
        if st.button("New conversation", use_container_width=True):
            st.session_state["active_thread_id"] = str(uuid.uuid4())
            st.session_state["chat_messages"] = []
            st.rerun()

        try:
            if demo:
                threads = _session_threads(client, st.session_state["demo_thread_ids"])
            else:
                threads = client.list_threads()
        except UIClientError as error:
            st.error(str(error))
            threads = []
        for thread in threads:
            thread_id = thread["thread_id"]
            title = thread.get("title") or "Untitled conversation"
            label = f"{title[:48]} · {_format_thread_date(thread.get('updated_at'))}"
            open_column, delete_column = st.columns([5, 1])
            if open_column.button(
                label,
                key=f"open-thread-{thread_id}",
                use_container_width=True,
                help=title,
            ):
                try:
                    opened = client.get_thread(thread_id)
                except UIClientError as error:
                    st.error(str(error))
                else:
                    st.session_state["active_thread_id"] = thread_id
                    st.session_state["chat_messages"] = [
                        {
                            "role": message["role"],
                            "content": message["content"],
                            "sources": message.get("sources", []),
                            "provider": message.get("provider"),
                            "model": message.get("model"),
                            "usage": message.get("usage"),
                        }
                        for message in opened["messages"]
                    ]
                    st.rerun()
            if delete_column.button(
                "Delete",
                key=f"delete-thread-{thread_id}",
                help="Delete this conversation",
            ):
                try:
                    client.delete_thread(thread_id)
                except UIClientError as error:
                    st.error(str(error))
                else:
                    if st.session_state["active_thread_id"] == thread_id:
                        st.session_state["active_thread_id"] = str(uuid.uuid4())
                        st.session_state["chat_messages"] = []
                    st.rerun()

        st.divider()
        st.header("Documents")
        if settings.demo_uploads_need_password:
            st.warning(DEMO_UPLOADS_NEED_PASSWORD)
        can_change = not demo or settings.demo_uploads_enabled
        if not can_change:
            st.caption(DEMO_READ_ONLY)
        else:
            if demo:
                st.caption(
                    f"Demo limits: {settings.demo_max_uploaded_documents} uploaded documents, "
                    f"{settings.upload_limit_mb} MB each."
                )
            uploaded = st.file_uploader(
                "Upload documents",
                type=SUPPORTED_EXTENSIONS,
                accept_multiple_files=True,
                **({"max_upload_size": settings.upload_limit_mb} if demo else {}),
            )
            if st.button("Upload selected files", use_container_width=True):
                for file in uploaded or []:
                    content = file.getvalue()
                    try:
                        with st.spinner(
                            f"Reading and indexing {file.name}... This can take a few minutes."
                        ):
                            client.upload_document(file.name, content)
                    except UIClientError as error:
                        st.error(f"Could not upload {file.name}: {error}")
                    else:
                        st.success(f"Uploaded {file.name}")

        demo_ready = True
        try:
            documents = client.list_documents()
            demo_ready = bool(documents) or not demo
        except UIClientError as error:
            st.error(str(error))
            documents = []
        for source in documents:
            if not can_change or (demo and settings.is_seed_document(source)):
                st.caption(source)
                continue
            source_key = hashlib.sha256(source.encode("utf-8")).hexdigest()
            source_column, remove_column = st.columns([5, 1])
            source_column.caption(source)
            if remove_column.button(
                "Delete",
                key=f"delete-document-{source_key}",
                help=f"Delete {source}",
            ):
                try:
                    client.delete_document(source)
                except UIClientError as error:
                    st.error(str(error))
                else:
                    st.rerun()

    for message in st.session_state["chat_messages"]:
        _show_message(st, message)

    if not demo_ready:
        st.info(DEMO_UPLOAD_FIRST if settings.demo_uploads_enabled else DEMO_NOT_READY)
    prompt = st.chat_input(
        "Ask a question about the sample documents"
        if demo
        else "Ask a question about your documents",
        max_chars=settings.max_question_chars if demo else None,
        disabled=not providers or not demo_ready,
    )
    if prompt:
        if demo and st.session_state["active_thread_id"] not in st.session_state["demo_thread_ids"]:
            st.session_state["demo_thread_ids"].append(st.session_state["active_thread_id"])
        user_message = {"role": "user", "content": prompt}
        st.session_state["chat_messages"].append(user_message)
        _show_message(st, user_message)
        with st.spinner("Thinking... This may take several minutes for a summary."):
            try:
                result = client.chat(
                    st.session_state["active_thread_id"], prompt, selected_provider
                )
            except UIClientError as error:
                (st.warning if demo else st.error)(str(error))
            else:
                answer = result["answer"]
                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": result.get("sources", []),
                    "provider": result.get("provider"),
                    "model": result.get("model"),
                    "usage": result.get("usage"),
                    "is_error": answer.startswith(
                        (
                            "The language model is unavailable.",
                            "The document may be too long to summarize",
                        )
                    ),
                }
                st.session_state["chat_messages"].append(assistant_message)
                _show_message(st, assistant_message)


if __name__ == "__main__":
    main()
