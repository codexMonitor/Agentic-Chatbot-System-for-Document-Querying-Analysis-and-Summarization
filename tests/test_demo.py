import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from doc_agent import app_service
from doc_agent.api.main import create_app
from doc_agent.app_service import (
    DEMO_NOT_READY,
    DEMO_READ_ONLY,
    DEMO_SEED_PROTECTED,
    DEMO_UPLOAD_FIRST,
    DEMO_UPLOADS_NEED_PASSWORD,
    DocAgentApp,
)
from doc_agent.config import Settings, load_settings
from doc_agent.services import Services, build_services
from doc_agent.services.errors import (
    DemoModeError,
    DocumentTooLargeError,
    UIClientError,
    UnsupportedDocumentTypeError,
    UsageLimitError,
)
from doc_agent.services.limits import BUSY, DAILY_LIMIT, SUMMARY_LIMIT, UsageLimiter
from doc_agent.services.llm import FakeLLM
from doc_agent.services.vectorstore import InMemoryVectorStore
from doc_agent.ui import app as ui_app
from doc_agent.ui.app import InProcessClient, create_client

ROOT = Path(__file__).parents[1]
ENTRY = ROOT / "streamlit_app.py"
BANNER = (
    "Please don't enter private information. Questions are sent to the Anthropic API; uploaded "
    "documents are also sent to the Gemini API for embeddings (free tier)."
)


class CountingLLM(FakeLLM):
    def __init__(self):
        self.tasks = []

    def invoke(self, prompt):
        self.tasks.append(re.search(r"### TASK: (\w+)", prompt).group(1))
        return super().invoke(prompt)


class Clock:
    def __init__(self):
        self.time = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)

    def __call__(self):
        return self.time


@pytest.fixture
def demo(tmp_path):
    """Build a demo facade on fakes; its LLM and clock are reachable for assertions."""
    apps = []

    def build(*, documents=True, llm=None, **options):
        options = {"demo_mode": True, **options}
        settings = Settings(checkpoint_db=str(tmp_path / f"{len(apps)}.sqlite"), **options)
        store = InMemoryVectorStore()
        if documents:
            store.add("paper.txt", ["Scrum organizes work into sprints.", "A sprint has a goal."])
        llm, clock = llm or CountingLLM(), Clock()
        services = Services(llm, store, UsageLimiter(settings, clock))
        app = DocAgentApp(services, settings)
        apps.append(app)
        return SimpleNamespace(app=app, llm=llm, clock=clock, store=store, services=services)

    yield build
    for app in apps:
        app.close()


def ask(app, session="s1", thread="t1", question="What is Scrum?"):
    return app.chat(thread, question, session_id=session)


# --- read-only documents ---


def test_demo_blocks_upload_and_delete_but_lists_documents(demo):
    env = demo()
    with pytest.raises(DemoModeError, match="turned off"):
        env.app.upload_document("new.txt", b"text")
    with pytest.raises(DemoModeError, match="turned off"):
        env.app.delete_document("paper.txt")
    assert env.app.list_documents() == ["paper.txt"]
    assert env.store.sources() == ["paper.txt"]

    client = InProcessClient(env.app, session_id="s1")
    with pytest.raises(UIClientError, match="turned off"):
        client.upload_document("new.txt", b"text")
    with pytest.raises(UIClientError, match="turned off"):
        client.delete_document("paper.txt")


def test_demo_api_refuses_everything_that_needs_a_session(demo):
    env = demo()
    with TestClient(create_app(env.services, env.app._settings)) as client:
        refused = [
            client.post("/documents", files={"file": ("a.txt", b"text", "text/plain")}),
            client.delete("/documents/paper.txt"),
            client.get("/threads"),
            client.post("/chat", json={"thread_id": "t1", "message": "What is Scrum?"}),
        ]
        assert [response.status_code for response in refused] == [403] * 4
        assert refused[0].json()["detail"] == DEMO_READ_ONLY
        assert client.get("/threads/t1").status_code == 404
        assert client.get("/documents").json() == {"documents": ["paper.txt"]}
    assert env.llm.tasks == []


def test_empty_store_says_not_ready_without_llm_calls(demo):
    env = demo(documents=False)
    with pytest.raises(DemoModeError, match="not ready") as error:
        ask(env.app)
    assert str(error.value) == DEMO_NOT_READY
    assert env.llm.tasks == []
    env.store.add("paper.txt", ["Scrum organizes work into sprints."])
    assert ask(env.app)["intent"] == "qa"


# --- optional uploads ---

UPLOADS = {
    "demo_allow_uploads": True,
    "app_password": "a-password",
    "demo_seed_documents": ("paper.txt",),
}


def upload(app, name="new.txt", content=b"Kanban limits work in progress.", session="s1"):
    return app.upload_document(name, content, unlocked_session=session)


@pytest.mark.parametrize("missing", ["demo_allow_uploads", "app_password"])
def test_uploads_need_both_the_setting_and_a_password(demo, missing, caplog):
    env = demo(**{key: value for key, value in UPLOADS.items() if key != missing})
    with pytest.raises(DemoModeError, match="turned off"):
        upload(env.app)
    with pytest.raises(DemoModeError, match="turned off"):
        env.app.delete_document("new.txt", unlocked_session="s1")
    assert env.store.sources() == ["paper.txt"]
    assert (DEMO_UPLOADS_NEED_PASSWORD in caplog.messages) == (missing == "app_password")


def test_uploads_need_a_visitor_who_passed_the_password(demo):
    env = demo(**UPLOADS)
    locked = InProcessClient(env.app, session_id="s1")
    for operation in (
        lambda: locked.upload_document("new.txt", b"text"),
        lambda: locked.delete_document("new.txt"),
        lambda: env.app.upload_document("new.txt", b"text"),
    ):
        with pytest.raises((UIClientError, DemoModeError), match="turned off"):
            operation()
    with TestClient(create_app(env.services, env.app._settings)) as api:
        response = api.post("/documents", files={"file": ("a.txt", b"text", "text/plain")})
        assert response.status_code == 403
        assert api.delete("/documents/new.txt").status_code == 403


def test_unlocked_visitor_can_upload_ask_about_and_delete_a_document(demo):
    env = demo(**UPLOADS)
    client = InProcessClient(env.app, session_id="s1", unlocked=True)
    assert client.list_documents() == ["paper.txt"]
    client.upload_document("new.txt", b"Kanban limits work in progress.")
    assert client.list_documents() == ["new.txt", "paper.txt"]
    sources = client.chat("t1", "What does Kanban limit?")["sources"]
    assert [item["source"] for item in sources] == ["new.txt"]
    assert client.delete_document("new.txt") == 1
    assert client.list_documents() == ["paper.txt"]


@pytest.mark.parametrize("name", ["paper.txt", "PAPER.TXT", "C:\\docs\\paper.txt", "../paper.txt"])
def test_preloaded_document_cannot_be_replaced(demo, name):
    env = demo(**UPLOADS)
    before = env.store.all_chunks()
    with pytest.raises(DemoModeError) as error:
        upload(env.app, name)
    assert str(error.value) == DEMO_SEED_PROTECTED
    assert env.store.all_chunks() == before


def test_preloaded_document_cannot_be_deleted(demo):
    env = demo(**UPLOADS)
    for name in ("paper.txt", "Paper.txt"):
        with pytest.raises(DemoModeError, match="cannot be replaced or deleted"):
            env.app.delete_document(name, unlocked_session="s1")
    assert env.store.sources() == ["paper.txt"]


@pytest.mark.parametrize(
    ("value", "protected"),
    [
        (None, ("2611.13436v1.pdf",)),
        ("", ()),
        (" ; ", ()),
        ("a.pdf; Báo cáo, 2026.pdf", ("a.pdf", "Báo cáo, 2026.pdf")),
    ],
)
def test_protected_documents_absent_empty_and_listed(clean_env, value, protected):
    if value is not None:
        clean_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", value)
    settings = load_settings()
    assert settings.demo_seed_documents == protected
    assert settings.is_seed_document("2611.13436v1.pdf") == (value is None)


def test_any_document_can_be_replaced_and_deleted_when_none_is_protected(demo):
    env = demo(**{**UPLOADS, "demo_seed_documents": ()}, demo_max_uploaded_documents=1)
    with pytest.raises(UsageLimitError, match="limit of 1 uploaded documents"):
        upload(env.app, "other.txt")
    upload(env.app, "paper.txt")
    assert [chunk.text for chunk in env.store.all_chunks()] == ["Kanban limits work in progress."]
    assert env.app.delete_document("paper.txt", unlocked_session="s1") == 1
    with pytest.raises(DemoModeError) as error:
        ask(env.app)
    assert str(error.value) == DEMO_UPLOAD_FIRST


def test_upload_size_and_type_limits(demo):
    env = demo(**UPLOADS, demo_max_upload_mb=1)
    with pytest.raises(DocumentTooLargeError, match="1 MB"):
        upload(env.app, content=b"x" * (1024 * 1024 + 1))
    with pytest.raises(UnsupportedDocumentTypeError):
        upload(env.app, "new.exe")
    assert env.store.sources() == ["paper.txt"]
    # The stricter of the demo and the general limit applies.
    assert Settings(demo_mode=True).upload_limit_mb == 5
    assert Settings(demo_mode=True, max_upload_mb=2).upload_limit_mb == 2
    assert Settings().upload_limit_mb == 20


def test_upload_count_cap_ignores_preloaded_documents(demo):
    env = demo(**UPLOADS, demo_max_uploaded_documents=2)
    upload(env.app, "a.txt")
    upload(env.app, "b.txt", session="s2")
    with pytest.raises(UsageLimitError, match="limit of 2 uploaded documents"):
        upload(env.app, "c.txt")
    upload(env.app, "a.txt")
    env.app.delete_document("a.txt", unlocked_session="s2")
    upload(env.app, "c.txt")
    assert env.store.sources() == ["b.txt", "c.txt", "paper.txt"]


def test_simultaneous_uploads_cannot_pass_the_count_cap(demo, monkeypatch):
    env = demo(**UPLOADS, demo_max_uploaded_documents=1, max_concurrent_requests=9)
    original = env.store.add
    monkeypatch.setattr(env.store, "add", lambda *args: (time.sleep(0.05), original(*args)))
    refused = []

    def attempt(name):
        try:
            upload(env.app, name)
        except UsageLimitError as error:
            refused.append(error)

    threads = [threading.Thread(target=attempt, args=(f"{i}.txt",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(refused) == 3
    assert len(env.store.sources()) == 2


def test_usage_limits_still_apply_with_uploads(demo):
    env = demo(**UPLOADS, max_requests_per_session=2, max_summaries_per_day=0)
    with pytest.raises(UsageLimitError, match="under 1000 characters"):
        ask(env.app, question="x" * 1001)
    # An upload counts as one request, because it spends embedding calls.
    upload(env.app)
    assert ask(env.app, question="Summarize the document")["answer"] == SUMMARY_LIMIT
    with pytest.raises(UsageLimitError, match="2 questions per visit"):
        upload(env.app, "other.txt")
    with pytest.raises(UsageLimitError, match="2 questions per visit"):
        ask(env.app)

    env = demo(**UPLOADS, max_requests_per_day=0)
    with pytest.raises(UsageLimitError) as error:
        upload(env.app)
    assert str(error.value) == DAILY_LIMIT


# --- isolation ---


def test_sessions_cannot_see_continue_or_delete_each_others_threads(demo):
    env = demo()
    alice, bob = (InProcessClient(env.app, session_id=name) for name in ("alice", "bob"))
    alice.chat("alice-thread", "What is Scrum?")
    calls = len(env.llm.tasks)

    with pytest.raises(UIClientError, match="not found"):
        bob.get_thread("alice-thread")
    with pytest.raises(UIClientError, match="only their own"):
        bob.chat("alice-thread", "What did they ask?")
    assert bob.delete_thread("alice-thread") is False
    for client in (alice, bob):
        with pytest.raises(UIClientError, match="only their own"):
            client.list_threads()
    with pytest.raises(DemoModeError):
        env.app.list_threads()
    assert env.app.get_thread("alice-thread") is None
    assert len(env.llm.tasks) == calls

    assert alice.get_thread("alice-thread")["title"] == "What is Scrum?"
    assert alice.delete_thread("alice-thread") is True


def test_threads_saved_before_a_restart_cannot_be_claimed(demo):
    env = demo()
    ask(env.app, thread="old")
    restarted = DocAgentApp(env.services, env.app._settings)
    with pytest.raises(DemoModeError, match="new conversation"):
        ask(restarted, session="stranger", thread="old")
    assert restarted.get_thread("old", "stranger") is None
    restarted.close()


def test_demo_chat_requires_a_session(demo):
    env = demo()
    with pytest.raises(DemoModeError):
        env.app.chat("t1", "What is Scrum?")
    assert env.llm.tasks == []


# --- spend limits ---


def test_per_session_cap(demo):
    env = demo(max_requests_per_session=2)
    ask(env.app, thread="a")
    ask(env.app, thread="b")
    calls = len(env.llm.tasks)
    with pytest.raises(UsageLimitError, match="2 questions per visit"):
        ask(env.app, thread="c")
    assert len(env.llm.tasks) == calls
    assert ask(env.app, session="s2", thread="d")["answer"]


def test_daily_cap_covers_all_sessions_and_resets_at_utc_midnight(demo):
    env = demo(max_requests_per_day=2)
    ask(env.app, "s1", "a")
    ask(env.app, "s2", "b")
    calls = len(env.llm.tasks)
    with pytest.raises(UsageLimitError) as error:
        ask(env.app, "s3", "c")
    assert str(error.value) == DAILY_LIMIT
    assert len(env.llm.tasks) == calls

    env.clock.time = datetime(2026, 12, 11, 23, 59, 59, tzinfo=timezone.utc)
    with pytest.raises(UsageLimitError):
        ask(env.app, "s3", "c")
    env.clock.time += timedelta(seconds=1)
    assert ask(env.app, "s3", "c")["answer"]


def test_summary_cap_stops_before_any_summarize_call(demo):
    env = demo(max_summaries_per_day=1)
    first = ask(env.app, "s1", "a", "Summarize the document")
    assert first["answer"] != SUMMARY_LIMIT
    assert "summarize_chunk" in env.llm.tasks

    env.llm.tasks.clear()
    second = ask(env.app, "s2", "b", "Summarize the document")
    assert second["answer"] == SUMMARY_LIMIT
    assert second["intent"] == "summarize"
    # Only the router ran, to find out that this is a summary request.
    assert env.llm.tasks == ["route"]
    assert ask(env.app, "s2", "c")["intent"] == "qa"

    env.clock.time += timedelta(days=1)
    assert ask(env.app, "s2", "d", "Summarize the document")["answer"] != SUMMARY_LIMIT


def test_concurrency_cap_is_friendly_and_frees_the_slot(demo):
    started, release = threading.Event(), threading.Event()

    class SlowLLM(CountingLLM):
        def invoke(self, prompt):
            started.set()
            assert release.wait(10)
            return super().invoke(prompt)

    env = demo(llm=SlowLLM(), max_concurrent_requests=1)
    thread = threading.Thread(target=ask, args=(env.app, "s1", "a"))
    thread.start()
    try:
        assert started.wait(10)
        with pytest.raises(UsageLimitError) as error:
            ask(env.app, "s2", "b")
        assert str(error.value) == BUSY
    finally:
        release.set()
        thread.join(10)
    assert ask(env.app, "s2", "b")["answer"]


def test_failed_request_frees_its_slot(demo):
    class BrokenLLM(CountingLLM):
        def invoke(self, prompt):
            raise RuntimeError("secret detail")

    env = demo(llm=BrokenLLM(), max_concurrent_requests=1)
    client = InProcessClient(env.app, session_id="s1")
    for thread in ("a", "b"):
        with pytest.raises(UIClientError, match="temporarily unavailable") as error:
            client.chat(thread, "What is Scrum?")
        assert "secret detail" not in str(error.value)


def test_question_length_cap(demo):
    env = demo(max_question_chars=20)
    with pytest.raises(UsageLimitError, match="under 20 characters"):
        ask(env.app, question="x" * 21)
    assert env.llm.tasks == []
    assert ask(env.app, question="Scrum " + "x" * 14)["answer"]


def test_demo_refuses_to_start_without_a_limiter(tmp_path):
    services = Services(FakeLLM(), InMemoryVectorStore())
    with pytest.raises(ValueError, match="usage limiter"):
        DocAgentApp(services, Settings(demo_mode=True, checkpoint_db=str(tmp_path / "x.sqlite")))


def test_limits_do_nothing_outside_demo_mode(demo):
    env = demo(
        demo_mode=False,
        max_requests_per_session=0,
        max_requests_per_day=0,
        max_summaries_per_day=0,
        max_question_chars=1,
    )
    app = env.app
    assert app.chat("t1", "What is Scrum?")["intent"] == "qa"
    assert app.chat("t2", "Summarize the document")["answer"] != SUMMARY_LIMIT
    assert app.upload_document("new.txt", b"text")["chunks"] == 1
    assert app.delete_document("new.txt") == 1
    assert len(app.list_threads()) == 2
    assert app.get_thread("t1") and app.delete_thread("t1")
    assert build_services(Settings()).limiter is None


# --- settings ---

LIMITS = {
    "MAX_REQUESTS_PER_SESSION": 30,
    "MAX_REQUESTS_PER_DAY": 300,
    "MAX_SUMMARIES_PER_DAY": 5,
    "MAX_CONCURRENT_REQUESTS": 2,
    "MAX_QUESTION_CHARS": 1000,
}

DEMO_SETTINGS = (
    "ALLOW_UPLOADS",
    "ALLOW_MODEL_SWITCH",
    "MAX_UPLOAD_MB",
    "MAX_UPLOADED_DOCUMENTS",
    "SEED_DOCUMENTS",
    "BANNER_TEXT",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Run from an empty folder with no app settings, restoring the environment afterwards."""
    monkeypatch.chdir(tmp_path)
    names = [name for name in os.environ if name.startswith("DOC_AGENT_")]
    names += [f"DOC_AGENT_{name}" for name in (*LIMITS, "DEMO_MODE", "APP_PASSWORD", "MODE")]
    names += [f"DOC_AGENT_DEMO_{name}" for name in DEMO_SETTINGS]
    names += ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SUPABASE_URL", "SUPABASE_API_KEY"]
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def test_demo_settings_defaults_overrides_and_documentation(clean_env):
    settings = load_settings()
    assert settings.demo_mode is False
    assert settings.app_password == ""
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DOC_AGENT_DEMO_MODE=false" in example
    assert "DOC_AGENT_APP_PASSWORD=" in example
    for name, default in LIMITS.items():
        assert getattr(settings, name.lower()) == default
        assert f"DOC_AGENT_{name}={default}\n" in example
        clean_env.setenv(f"DOC_AGENT_{name}", "7")
    assert settings.demo_allow_uploads is False
    assert settings.demo_max_upload_mb == settings.demo_max_uploaded_documents == 5
    assert settings.demo_seed_documents == ("2611.13436v1.pdf",)
    assert settings.demo_banner_text == BANNER
    assert "DOC_AGENT_DEMO_BANNER_TEXT=\n" in example
    for line in (
        "DOC_AGENT_DEMO_ALLOW_UPLOADS=false",
        "DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH=false",
        f"DOC_AGENT_GEMINI_MODEL={settings.gemini_model}",
        "DOC_AGENT_DEMO_MAX_UPLOAD_MB=5",
        "DOC_AGENT_DEMO_MAX_UPLOADED_DOCUMENTS=5",
        "DOC_AGENT_DEMO_SEED_DOCUMENTS=2611.13436v1.pdf",
    ):
        assert f"{line}\n" in example
    clean_env.setenv("DOC_AGENT_DEMO_ALLOW_UPLOADS", "true")
    clean_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", "Báo cáo, 2026.pdf; b.txt;")
    settings = load_settings()
    assert settings.demo_seed_documents == ("Báo cáo, 2026.pdf", "b.txt")
    # Uploads need demo mode and a password as well.
    assert not settings.demo_uploads_enabled and not settings.demo_uploads_need_password

    clean_env.setenv("DOC_AGENT_DEMO_MODE", "True")
    assert load_settings().demo_uploads_need_password
    assert not load_settings().demo_uploads_enabled
    clean_env.setenv("DOC_AGENT_APP_PASSWORD", "hidden-word")
    assert load_settings().demo_uploads_enabled
    settings = load_settings()
    assert settings.demo_mode is True
    assert all(getattr(settings, name.lower()) == 7 for name in LIMITS)
    assert "hidden-word" not in repr(settings)

    clean_env.setenv("DOC_AGENT_MAX_REQUESTS_PER_DAY", "-1")
    with pytest.raises(ValueError, match="MAX_REQUESTS_PER_DAY"):
        load_settings()


def test_demo_needs_embedded_mode_and_shares_one_facade(tmp_path):
    settings = Settings(demo_mode=True, checkpoint_db=str(tmp_path / "shared.sqlite"))
    with pytest.raises(ValueError, match="embedded"):
        create_client(replace(settings, ui_mode="http"))
    first, second = create_client(settings), create_client(settings)
    assert first._app is second._app
    assert first._session_id != second._session_id
    first._app.close()


# --- user interface ---


def app_test(path=ENTRY):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(path), default_timeout=30)


@pytest.fixture
def demo_env(clean_env, tmp_path):
    """Environment for the UI in demo mode, on a persistent store with one document."""
    pytest.importorskip("streamlit.testing.v1")
    clean_env.setenv("DOC_AGENT_DEMO_MODE", "true")
    clean_env.setenv("DOC_AGENT_CHECKPOINT_DB", str(tmp_path / "ui.sqlite"))
    app = app_service.shared_app(load_settings())
    app._services.store.add("paper.txt", ["Scrum organizes work into sprints."])
    yield clean_env
    app.close()


def test_demo_ui_shows_banner_and_no_document_controls(demo_env):
    at = app_test().run()
    assert not at.exception
    captions = [item.value for item in at.main.caption]
    assert captions == [BANNER]
    assert not at.warning
    captions = [item.value for item in at.caption]
    assert DEMO_READ_ONLY in captions and "paper.txt" in captions
    assert [button.label for button in at.button] == ["New conversation"]
    assert not at.get("file_uploader")
    assert not at.chat_input[0].disabled
    # This text tells the owner that demo mode is on, with or without uploads.
    assert at.chat_input[0].placeholder == "Ask a question about the sample documents"


def test_banner_can_be_reworded_but_not_emptied(demo_env):
    demo_env.setenv("DOC_AGENT_DEMO_BANNER_TEXT", "  Xin đừng nhập\n thông tin riêng tư. ")
    assert load_settings().demo_banner_text == "Xin đừng nhập thông tin riêng tư."
    app = app_service.shared_app(load_settings())
    at = app_test().run()
    assert at.main.caption[0].value == "Xin đừng nhập thông tin riêng tư."
    app.close()
    demo_env.setenv("DOC_AGENT_DEMO_BANNER_TEXT", " ")
    assert load_settings().demo_banner_text == BANNER


def test_banner_is_absent_outside_demo_mode(demo_env):
    demo_env.setenv("DOC_AGENT_DEMO_MODE", "false")
    at = app_test().run()
    assert not at.exception
    assert BANNER not in [item.value for item in at.caption]
    assert at.chat_input[0].placeholder == "Ask a question about your documents"


def test_two_browser_sessions_see_only_their_own_threads(demo_env):
    alice, bob = app_test().run(), app_test().run()
    alice.chat_input[0].set_value("What is Scrum for Alice?").run()
    bob.chat_input[0].set_value("What is Scrum for Bob?").run()
    for at, own, other in ((alice, "Alice", "Bob"), (bob, "Bob", "Alice")):
        at.run()
        assert not at.exception
        text = " ".join(
            [button.label for button in at.button] + [item.value for item in at.markdown]
        )
        assert own in text and other not in text
        assert any(own in button.label for button in at.button)
        assert len(at.session_state["demo_thread_ids"]) == 1


def test_limit_message_reaches_the_visitor(demo_env):
    demo_env.setenv("DOC_AGENT_MAX_REQUESTS_PER_DAY", "0")
    app = app_service.shared_app(load_settings())
    app._services.store.add("paper.txt", ["Scrum organizes work into sprints."])
    at = app_test().run()
    at.chat_input[0].set_value("What is Scrum?").run()
    assert not at.exception
    assert DAILY_LIMIT in [item.value for item in at.warning]
    app.close()


def test_empty_demo_shows_not_ready_and_disables_chat(demo_env):
    app_service.shared_app(load_settings())._services.store.delete("paper.txt")
    at = app_test().run()
    assert DEMO_NOT_READY in [item.value for item in at.info]
    assert at.chat_input[0].disabled


def test_unexpected_startup_failure_is_hidden_from_visitors(demo_env):
    def fail(**kwargs):
        raise RuntimeError("internal detail")

    demo_env.setattr(ui_app, "create_client", fail)
    at = app_test().run()
    assert not at.exception
    assert [item.value for item in at.error] == [ui_app.DEMO_UNAVAILABLE]


def test_password_gate(demo_env):
    demo_env.setenv("DOC_AGENT_APP_PASSWORD", "mật khẩu")
    app = app_service.shared_app(load_settings())
    at = app_test().run()
    assert at.text_input[0].label == "Password"
    assert not at.chat_input

    at.text_input[0].set_value("wrong")
    at.button[0].click().run()
    assert "not correct" in at.error[0].value
    assert not at.chat_input

    at.text_input[0].set_value("mật khẩu")
    at.button[0].click().run()
    assert at.chat_input and not at.text_input and not at.exception
    app.close()


def test_ui_warns_when_uploads_are_requested_without_a_password(demo_env):
    demo_env.setenv("DOC_AGENT_DEMO_ALLOW_UPLOADS", "true")
    app = app_service.shared_app(load_settings())
    at = app_test().run()
    assert DEMO_UPLOADS_NEED_PASSWORD in [item.value for item in at.warning]
    assert DEMO_READ_ONLY in [item.value for item in at.caption]
    assert not at.get("file_uploader")
    app.close()


def test_ui_uploads_and_deletes_after_the_password(demo_env):
    demo_env.setenv("DOC_AGENT_DEMO_ALLOW_UPLOADS", "true")
    demo_env.setenv("DOC_AGENT_APP_PASSWORD", "a-password")
    demo_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", "paper.txt")
    app = app_service.shared_app(load_settings())
    store = app._services.store
    store.add("paper.txt", ["Scrum organizes work into sprints."])
    at = app_test().run()
    assert not at.get("file_uploader")
    # The notice is shown before the password too.
    notice = f"{BANNER} Uploaded documents are visible to all visitors."
    assert at.main.caption[0].value == notice

    at.text_input[0].set_value("a-password")
    at.button[0].click().run()
    assert at.get("file_uploader")
    assert at.main.caption[0].value == notice
    assert at.chat_input[0].placeholder == "Ask a question about the sample documents"
    # The sample document has no delete button.
    assert "Delete" not in [button.label for button in at.button]

    if not hasattr(at, "file_uploader"):
        pytest.skip("this Streamlit version cannot test file uploads")
    at.file_uploader[0].set_value([("new.txt", b"Kanban limits work.", "text/plain")])
    next(b for b in at.button if b.label == "Upload selected files").click().run()
    assert not at.exception and not at.error
    assert store.sources() == ["new.txt", "paper.txt"]
    next(b for b in at.button if b.label == "Delete").click().run()
    assert not at.exception
    assert store.sources() == ["paper.txt"]
    app.close()


def test_ui_asks_for_an_upload_when_the_last_document_is_deleted(demo_env):
    demo_env.setenv("DOC_AGENT_DEMO_ALLOW_UPLOADS", "true")
    demo_env.setenv("DOC_AGENT_APP_PASSWORD", "a-password")
    demo_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", "")
    app = app_service.shared_app(load_settings())
    app._services.store.add("2611.13436v1.pdf", ["Scrum organizes work into sprints."])
    at = app_test().run()
    assert not at.info  # nothing about documents before the password
    at.text_input[0].set_value("a-password")
    at.button[0].click().run()
    assert not at.chat_input[0].disabled and not at.info

    next(b for b in at.button if b.label == "Delete").click().run()
    assert not at.exception
    assert app._services.store.sources() == []
    assert [item.value for item in at.info] == [DEMO_UPLOAD_FIRST]
    assert at.chat_input[0].disabled
    assert at.get("file_uploader")
    app.close()


# --- host files ---


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_file_runs_without_keys_or_packages_missing_on_the_host(clean_env, tmp_path):
    pytest.importorskip("streamlit")
    code = f"""
import sys, socket, runpy
for name in ("chromadb", "fastapi"):
    sys.modules[name] = None
def refuse(*args, **kwargs):
    raise AssertionError("network used")
socket.socket.connect = refuse
runpy.run_path({str(ENTRY)!r}, run_name="streamlit_app")
import doc_agent.ui.app
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_streamlit_secrets_override_the_environment_and_are_optional(clean_env):
    streamlit = pytest.importorskip("streamlit")
    module = load_module(ENTRY)
    clean_env.setenv("DOC_AGENT_MAX_REQUESTS_PER_DAY", "9")
    clean_env.setenv("UNRELATED", "kept")
    secrets = {
        "DOC_AGENT_DEMO_MODE": True,
        "DOC_AGENT_DEMO_SEED_DOCUMENTS": "",
        "ANTHROPIC_API_KEY": "placeholder",
        "GEMINI_API_KEY": "placeholder",
        "UNRELATED": "no",
    }
    clean_env.setattr(streamlit, "secrets", secrets)
    module.load_secrets()
    assert load_settings().demo_mode is True
    assert load_settings().max_requests_per_day == 9
    assert load_settings().demo_seed_documents == ()
    assert os.environ["GEMINI_API_KEY"] == os.environ["ANTHROPIC_API_KEY"] == "placeholder"
    assert os.environ["UNRELATED"] == "kept"

    class NoSecrets:
        def __iter__(self):
            raise FileNotFoundError

    clean_env.setattr(streamlit, "secrets", NoSecrets())
    module.load_secrets()


def test_host_requirements_match_the_lock_file_and_skip_unused_packages():
    def pins(name):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        return dict(line.lower().split("==") for line in lines if "==" in line)

    host, lock = pins("requirements.txt"), pins("requirements.lock")
    assert host.items() <= lock.items()
    assert {"anthropic", "pypdf", "python-docx", "openpyxl"} <= host.keys()
    assert not {"chromadb", "fastapi"} & host.keys()


def test_secrets_example_matches_the_settings(clean_env):
    tomllib = pytest.importorskip("tomllib")
    text = (ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
    values = tomllib.loads(text)
    module = load_module(ENTRY)
    # Every setting shown, commented out or not, must exist. Names that the entry file does not copy
    # are LangSmith's, which reads them from the environment, where Streamlit puts every secret.
    documented = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in re.findall(r"^(?:# )?([A-Z_]+) = ", text, re.MULTILINE):
        assert re.search(rf"^(?:# )?{name}=", documented, re.MULTILINE)
        assert name.startswith(("DOC_AGENT_", "LANGSMITH_")) or name in module._SECRET_NAMES
    # A second line, even commented out, invites a duplicate that makes the file unreadable.
    assert len(re.findall(r"^(?:# )?LANGSMITH_TRACING = ", text, re.MULTILINE)) == 1
    assert values["LANGSMITH_TRACING"] == "false"
    for name, value in values.items():
        clean_env.setenv(name, value)
    settings = load_settings()
    assert settings.demo_mode is True
    assert settings.vector_store == "supabase"
    assert settings.demo_allow_uploads is False
    assert settings.demo_allow_model_switch is False
    assert '# DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH = "true"' in text
    assert settings.demo_seed_documents == Settings().demo_seed_documents
    assert settings.llm_provider == "anthropic"
    assert settings.anthropic_model == "claude-haiku-5-5"
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_model == "gemini-embedding-001"
    assert all(values[name].startswith("your-") for name in values if name.endswith("_KEY"))
    assert '# DOC_AGENT_DEMO_ALLOW_UPLOADS = "true"' in text
    assert f'# DOC_AGENT_DEMO_BANNER_TEXT = "{settings.demo_banner_text}"' in text


# --- seeding ---


@pytest.fixture
def seed(clean_env, tmp_path):
    module = load_module(ROOT / "scripts" / "seed_demo.py")
    store = InMemoryVectorStore()
    clean_env.setattr(module, "build_services", lambda settings: Services(FakeLLM(), store))
    clean_env.setenv("DOC_AGENT_VECTOR_STORE", "chroma")
    document = tmp_path / "Báo cáo.txt"
    document.write_text("Scrum organizes work into sprints. " * 30, encoding="utf-8")
    return SimpleNamespace(main=module.main, module=module, store=store, document=document)


def test_seed_is_idempotent_and_prints_the_chunk_count(seed, capsys):
    assert seed.main([str(seed.document)]) == 0
    first = seed.store.all_chunks()
    assert seed.main([str(seed.document.parent)]) == 0
    assert seed.store.all_chunks() == first
    assert f"Báo cáo.txt: {len(first)} chunks" in capsys.readouterr().out
    assert seed.module.DEFAULT_FILE.name == "2611.13436v1.pdf"


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"DOC_AGENT_DEMO_MODE": "true"}, "must not run on the host"),
        ({"DOC_AGENT_VECTOR_STORE": "memory"}, "lost on exit"),
        ({"DOC_AGENT_VECTOR_STORE": "supabase"}, "real embeddings"),
    ],
)
def test_seed_refuses_unsafe_settings(seed, clean_env, capsys, environment, message):
    for name, value in environment.items():
        clean_env.setenv(name, value)
    assert seed.main([str(seed.document)]) == 1
    assert message in capsys.readouterr().err
    assert seed.store.sources() == []


def test_seed_warns_about_documents_missing_from_the_protected_list(seed, clean_env, capsys):
    assert seed.main([str(seed.document)]) == 0
    line = 'DOC_AGENT_DEMO_SEED_DOCUMENTS = "2611.13436v1.pdf;Báo cáo.txt"'
    assert line in capsys.readouterr().out
    clean_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", "2611.13436v1.pdf;Báo cáo.txt")
    assert seed.main([str(seed.document)]) == 0
    assert "WARNING" not in capsys.readouterr().out
    assert seed.module.DEFAULT_FILE.name in Settings().demo_seed_documents
    # An empty list is a choice to protect nothing.
    clean_env.setenv("DOC_AGENT_DEMO_SEED_DOCUMENTS", "")
    assert seed.main([str(seed.document)]) == 0
    assert "WARNING" not in capsys.readouterr().out


def test_seed_reports_missing_and_clashing_files(seed, capsys, tmp_path):
    assert seed.main([str(tmp_path / "missing.txt")]) == 1
    assert seed.main([str(seed.document), str(seed.document)]) == 1
    errors = capsys.readouterr().err
    assert "not found" in errors and "same name" in errors
