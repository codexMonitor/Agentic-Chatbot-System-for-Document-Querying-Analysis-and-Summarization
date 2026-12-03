import logging
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from doc_agent.api.main import create_app
from doc_agent.config import Settings
from doc_agent.services import Services
from doc_agent.services.errors import LLMError
from doc_agent.services.llm import FakeLLM
from doc_agent.services.vectorstore import InMemoryVectorStore

_DOCUMENT_TEXT = b"Scrum organizes work into sprints."


def test_api_configures_logging_from_settings(tmp_path):
    settings = Settings(checkpoint_db=str(tmp_path / "checkpoints.sqlite"), log_level="ERROR")
    services = Services(llm=FakeLLM(), store=InMemoryVectorStore())
    with TestClient(create_app(services, settings)):
        assert logging.getLogger("doc_agent").level == logging.ERROR


def _client(tmp_path, *, llm=None, store=None):
    settings = Settings(
        checkpoint_db=str(tmp_path / "checkpoints.sqlite"),
        max_upload_mb=1,
    )
    services = Services(llm=llm or FakeLLM(), store=store or InMemoryVectorStore())
    return TestClient(create_app(services, settings))


def test_health_upload_list_chat_and_delete(tmp_path):
    with _client(tmp_path) as client:
        assert client.get("/health").json() == {"status": "ok"}

        uploaded = client.post(
            "/documents",
            files={"file": ("../notes.txt", _DOCUMENT_TEXT, "text/plain")},
        )
        assert uploaded.status_code == 200
        assert uploaded.json() == {"source": "notes.txt", "chunks": 1}
        assert client.get("/documents").json() == {"documents": ["notes.txt"]}

        response = client.post(
            "/chat", json={"thread_id": "test-thread", "message": "What is Scrum?"}
        )
        assert response.status_code == 200
        response_body = response.json()
        assert response_body["intent"] == "qa"
        assert response_body["answer"] == (
            "[fake-llm:qa] Context: [1] (notes.txt#0) Scrum organizes work into sprints. "
            "Question: What is Scrum? Answer in English."
        )
        assert response_body["sources"] == [{"n": 1, "source": "notes.txt", "position": 0}]
        assert response_body["provider"] == "fake"
        assert response_body["model"] == ""
        assert response_body["usage"]["llm_calls"] == 2
        assert response_body["usage"]["input_tokens"] > 0

        deleted = client.delete("/documents/notes.txt")
        assert deleted.status_code == 200
        assert deleted.json() == {"removed": 1}
        assert client.get("/documents").json() == {"documents": []}


def test_summary_failure_counts_reach_api_and_do_not_leak_to_next_turn(tmp_path):
    class PartialLLM(FakeLLM):
        def invoke(self, prompt):
            if "### TASK: summarize_chunk" in prompt and prompt.endswith("missing"):
                raise LLMError("unavailable")
            return super().invoke(prompt)

    store = InMemoryVectorStore()
    store.add("notes.txt", ["Scrum sprints", "missing"])
    settings = Settings(
        checkpoint_db=str(tmp_path / "checkpoints.sqlite"), summarize_retry_pause_s=0
    )
    with TestClient(create_app(Services(llm=PartialLLM(), store=store), settings)) as client:
        response = client.post(
            "/chat", json={"thread_id": "test", "message": "Summarize the document"}
        ).json()
        assert "Note: 1 of 2 parts could not be processed" in response["answer"]
        for key, value in {
            "failed_chunks": 1, "recovered_chunks": 0, "failed_merges": 0
        }.items():
            assert response[key] == response["usage"][key] == value
        next_response = client.post(
            "/chat", json={"thread_id": "test", "message": "What is Scrum?"}
        ).json()
        assert next_response["intent"] == "qa"
        assert next_response["failed_chunks"] == next_response["usage"]["failed_chunks"] == 0


def test_upload_rejects_unsupported_type(tmp_path):
    with _client(tmp_path) as client:
        response = client.post(
            "/documents", files={"file": ("payload.exe", b"no", "application/octet-stream")}
        )
    assert response.status_code == 415


@pytest.mark.parametrize(
    ("filename", "detail"),
    [
        ("legacy.xls", "legacy Excel .xls files are not supported"),
        ("macro.xlsm", "macro-enabled Excel files are not supported"),
    ],
)
def test_upload_rejects_legacy_and_macro_excel(tmp_path, filename, detail):
    with _client(tmp_path) as client:
        response = client.post(
            "/documents", files={"file": (filename, b"not opened", "application/octet-stream")}
        )

    assert response.status_code == 415
    assert detail in response.json()["detail"]


def test_xlsx_upload_and_chat_citation_include_sheet_rows(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Q3"
    sheet.append(["Region", "Revenue"])
    sheet.append(["North", 1200])
    content = BytesIO()
    workbook.save(content)

    with _client(tmp_path) as client:
        uploaded = client.post(
            "/documents",
            files={"file": ("report.xlsx", content.getvalue(), "application/octet-stream")},
        )
        answer = client.post(
            "/chat",
            json={"thread_id": "excel-thread", "message": "What is the revenue for North?"},
        )

    assert uploaded.status_code == 200
    assert uploaded.json() == {"source": "report.xlsx", "chunks": 1}
    assert answer.status_code == 200
    assert answer.json()["sources"][0]["source"] == 'report.xlsx, Sheet "Q3", rows 2-2'


def test_upload_rejects_oversized_content(tmp_path):
    with _client(tmp_path) as client:
        response = client.post(
            "/documents",
            files={"file": ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
        )
    assert response.status_code == 413


def test_upload_reports_invalid_utf8(tmp_path):
    with _client(tmp_path) as client:
        response = client.post("/documents", files={"file": ("bad.txt", b"\xff", "text/plain")})
    assert response.status_code == 400


def test_chat_rejects_blank_messages(tmp_path):
    with _client(tmp_path) as client:
        response = client.post("/chat", json={"thread_id": "t1", "message": "  "})
    assert response.status_code == 422


def test_threads_list_reopen_survive_restart_and_delete(tmp_path):
    settings = Settings(checkpoint_db=str(tmp_path / "persistent.sqlite"))
    services = Services(llm=FakeLLM(), store=InMemoryVectorStore())
    with TestClient(create_app(services, settings)) as client:
        client.post("/chat", json={"thread_id": "thread-1", "message": "Hello"})
        client.post("/chat", json={"thread_id": "thread-1", "message": "Thanks"})

        listed = client.get("/threads")
        assert listed.status_code == 200
        assert len(listed.json()["threads"]) == 1
        assert listed.json()["threads"][0]["thread_id"] == "thread-1"
        assert listed.json()["threads"][0]["title"] == "Hello"
        assert listed.json()["threads"][0]["updated_at"]

        opened = client.get("/threads/thread-1")
        assert opened.status_code == 200
        assert [message["role"] for message in opened.json()["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

    restarted_services = Services(llm=FakeLLM(), store=InMemoryVectorStore())
    with TestClient(create_app(restarted_services, settings)) as restarted:
        reopened = restarted.get("/threads/thread-1")
        assert reopened.status_code == 200
        assert reopened.json()["title"] == "Hello"
        assert reopened.json()["messages"] == opened.json()["messages"]

        deleted = restarted.delete("/threads/thread-1")
        assert deleted.status_code == 200
        assert deleted.json() == {"thread_id": "thread-1", "deleted": True}
        assert restarted.get("/threads/thread-1").status_code == 404
        assert restarted.get("/threads").json() == {"threads": []}


@pytest.mark.parametrize(
    ("question", "task"),
    [
        ("What is Scrum?", "qa"),
        ("Compare Scrum and LangGraph", "analysis"),
        ("Hello", "chat"),
    ],
)
def test_chat_deadline_covers_qa_analysis_and_chat(tmp_path, monkeypatch, question, task):
    now = [0.0]
    monkeypatch.setattr("doc_agent.services.errors._monotonic", lambda: now[0])

    class SlowLLM(FakeLLM):
        def invoke(self, prompt):
            answer = super().invoke(prompt)
            if f"### TASK: {task}" in prompt:
                now[0] += 121
            return answer

    store = InMemoryVectorStore()
    store.add("notes.txt", ["Scrum organizes work into sprints. LangGraph builds workflows."])
    with _client(tmp_path, llm=SlowLLM(), store=store) as client:
        response = client.post("/chat", json={"thread_id": "slow", "message": question})
    assert response.status_code == 200
    assert (
        response.json()["intent"]
        == {
            "qa": "qa",
            "analysis": "analysis",
            "chat": "chat",
        }[task]
    )
    assert response.json()["answer"] == "The language model is unavailable. Please try again."


def test_summarize_deadline_has_a_friendly_document_length_message(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("doc_agent.services.errors._monotonic", lambda: now[0])

    class SlowSummaryLLM(FakeLLM):
        def invoke(self, prompt):
            answer = super().invoke(prompt)
            if "### TASK: summarize_chunk" in prompt:
                now[0] += 601
            return answer

    store = InMemoryVectorStore()
    store.add("notes.txt", ["Scrum organizes work into sprints."])
    with _client(tmp_path, llm=SlowSummaryLLM(), store=store) as client:
        response = client.post(
            "/chat", json={"thread_id": "slow-summary", "message": "Summarize the document"}
        )
    assert response.status_code == 200
    assert response.json()["intent"] == "summarize"
    assert response.json()["answer"] == (
        "The document may be too long to summarize within the time limit. Please try again later."
    )


def test_chat_deadline_is_shared_across_llm_calls(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("doc_agent.services.errors._monotonic", lambda: now[0])

    class SlowLLM(FakeLLM):
        def invoke(self, prompt):
            answer = super().invoke(prompt)
            if "### TASK: rewrite" in prompt:
                now[0] += 119
            elif "### TASK: qa" in prompt:
                now[0] += 2
            return answer

    store = InMemoryVectorStore()
    store.add("notes.txt", ["Scrum organizes work into sprints."])
    with _client(tmp_path, llm=SlowLLM(), store=store) as client:
        client.post("/chat", json={"thread_id": "shared", "message": "What is Scrum?"})
        response = client.post(
            "/chat", json={"thread_id": "shared", "message": "What are Scrum teams?"}
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "The language model is unavailable. Please try again."


def test_provider_selection_and_history_use_per_request_models(tmp_path, monkeypatch):
    from doc_agent.services.llm import LLM_PROVIDERS

    calls = []

    class SelectedLLM(FakeLLM):
        def __init__(self, settings):
            self.model = settings.anthropic_model

        def invoke(self, prompt):
            calls.append(self.model)
            return super().invoke(prompt)

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setitem(LLM_PROVIDERS, "anthropic", SelectedLLM)
    with _client(tmp_path) as client:
        providers = client.get("/providers").json()["providers"]
        assert [item["provider"] for item in providers] == ["gemini", "anthropic", "fake"]
        response = client.post(
            "/chat",
            json={
                "thread_id": "models",
                "message": "Hello",
                "provider": "anthropic",
                "model": "claude-test",
            },
        )
        assert response.status_code == 200
        assert response.json()["provider"] == "anthropic"
        assert response.json()["model"] == "claude-test"
        assert calls and set(calls) == {"claude-test"}
        default = client.post("/chat", json={"thread_id": "models", "message": "Thanks"})
        assert default.json()["provider"] == "fake"
        history = client.get("/threads/models").json()["messages"]
        assert [
            (item["provider"], item["model"]) for item in history if item["role"] == "assistant"
        ] == [
            ("anthropic", "claude-test"),
            ("fake", ""),
        ]


def test_missing_provider_is_hidden_and_explicit_selection_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with _client(tmp_path) as client:
        assert client.get("/providers").json() == {"providers": [{"provider": "fake", "model": ""}]}
        response = client.post(
            "/chat", json={"thread_id": "t", "message": "Hello", "provider": "anthropic"}
        )
    assert response.status_code == 400
    assert "provider not configured" in response.json()["detail"]


def test_provider_access_failure_suggests_switching(tmp_path):
    from doc_agent.services.errors import ProviderAccessError

    class DeniedLLM:
        def invoke(self, prompt):
            raise ProviderAccessError("Authentication failed. Switch to another provider.")

    with _client(tmp_path, llm=DeniedLLM()) as client:
        response = client.post("/chat", json={"thread_id": "t", "message": "Hello"})
    assert response.status_code == 403
    assert "Switch to another provider" in response.json()["detail"]
