"""Failed uploads in the hosted demo, through the real embedder and store code on stub clients."""

import ast
import importlib.metadata
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from doc_agent.app_service import DocAgentApp
from doc_agent.config import Settings, load_settings
from doc_agent.services import Services, errors, uploads
from doc_agent.services.embeddings import FakeEmbedder, GeminiEmbedder
from doc_agent.services.ingestion import LOADERS
from doc_agent.services.limits import UsageLimiter
from doc_agent.services.llm import FakeLLM
from doc_agent.services.vectorstore import (
    ChromaVectorStore,
    InMemoryVectorStore,
    SupabaseVectorStore,
)
from doc_agent.ui.app import DEMO_UNAVAILABLE, InProcessClient, UIClientError

ROOT = Path(__file__).parents[1]
LONG_TEXT = ("word " * 10_800).encode()  # 120 chunks


class ProviderError(Exception):
    def __init__(self, code, message="provider detail"):
        super().__init__(message)
        self.code = code


class StubGemini:
    """Embedding client whose `behave(call_number)` can advance the clock or raise."""

    def __init__(self):
        self.models = self
        self.batches = []
        self.behave = lambda call: None

    def embed_content(self, model, contents):
        self.batches.append(len(contents))
        self.behave(len(self.batches))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 2.0]) for _ in contents], usage_metadata=None
        )


class StubSupabase:
    """In-memory stand-in for the Supabase client calls that the store makes."""

    def __init__(self):
        self.documents = {}
        self.fail = {}  # rpc name -> exception
        self.partial = False

    def rpc(self, name, params):
        self.name, self.params = name, params
        return self

    def execute(self):
        name, params = self.name, self.params
        if name == "doc_agent_replace_source":
            if name in self.fail:
                if self.partial:
                    self.documents[params["source_name"]] = ["first chunk"]
                raise self.fail[name]
            self.documents[params["source_name"]] = [row["text"] for row in params["chunks"]]
            return SimpleNamespace(data=None)
        if name in self.fail:
            raise self.fail[name]
        if name == "doc_agent_delete_source":
            return SimpleNamespace(data=len(self.documents.pop(params["source_name"], [])))
        return SimpleNamespace(data="embedder")

    def table(self, name):
        if "sources" in self.fail:
            raise self.fail["sources"]
        rows = [
            {"text": text, "source": source, "position": position}
            for source, texts in self.documents.items()
            for position, text in enumerate(texts)
        ]
        query = SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))
        for step in ("select", "eq", "order", "range"):
            setattr(query, step, lambda *args: query)
        return query


@pytest.fixture
def clock(monkeypatch):
    """A simulated clock: retry waits advance it and nothing really sleeps."""
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    clock.advance = advance
    monkeypatch.setattr(errors, "_monotonic", lambda: clock.now)
    monkeypatch.setattr(errors.time, "sleep", advance)
    return clock


@pytest.fixture
def demo(tmp_path, clock):
    apps = []

    def build(store=None, **options):
        gemini, supabase = StubGemini(), StubSupabase()
        options = {"demo_allow_uploads": True, "app_password": "a-password", **options}
        settings = Settings(
            demo_mode=True,
            embedding_model="model",
            checkpoint_db=str(tmp_path / f"{len(apps)}.sqlite"),
            **options,
        )
        store = store or SupabaseVectorStore(
            GeminiEmbedder(settings, client=gemini), "embedder", client=supabase
        )
        app = DocAgentApp(Services(FakeLLM(), store, UsageLimiter(settings)), settings)
        apps.append(app)
        client = InProcessClient(app, session_id="s1", unlocked=True)
        return SimpleNamespace(client=client, gemini=gemini, supabase=supabase, app=app)

    yield build
    for app in apps:
        app.close()


def failure(env, name="new.txt", content=LONG_TEXT):
    with pytest.raises(UIClientError) as error:
        env.client.upload_document(name, content)
    assert str(error.value) != DEMO_UNAVAILABLE
    return str(error.value)


def log_line(caplog):
    lines = [line for line in caplog.messages if line.startswith("upload failed:")]
    assert len(lines) == 1
    return lines[0]


# --- the cause of the failed uploads in the hosted demo ---


@pytest.mark.parametrize(
    ("name", "package"), [("a.pdf", "pypdf"), ("a.docx", "docx"), ("a.xlsx", "openpyxl")]
)
def test_missing_document_reader_is_reported_and_logged(demo, monkeypatch, caplog, name, package):
    # The host installed requirements.txt, which did not list the document readers.
    monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setattr("doc_agent.services.ingestion._preflight_xlsx", lambda *args: None)
    assert "cannot read that type of file" in failure(demo(), name, b"content")
    line = log_line(caplog)
    assert "error=ModuleNotFoundError" in line and "stage=read" in line


def test_host_requirements_cover_every_package_the_demo_imports():
    imported = set()
    for path in (ROOT / "src" / "doc_agent").rglob("*.py"):
        if path.parent.name in {"api", "eval"}:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
    third_party = imported - set(sys.stdlib_module_names) - {"doc_agent"}
    assert {"pypdf", "docx", "openpyxl"} <= third_party

    def normal(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    host = {normal(line.split("==")[0]) for line in lines if "==" in line}
    owners = importlib.metadata.packages_distributions()
    missing = {
        module
        for module in third_party
        if module in owners and not host & {normal(name) for name in owners[module]}
    }
    # Not used on the host.
    assert missing - {"chromadb", "anthropic"} == set()


# --- slow, rate-limited and failing embeddings ---


def test_upload_uses_batches_and_its_own_time_budget(demo, clock):
    env = demo()
    # Longer than the 120 seconds for questions, shorter than the 240 for uploads.
    env.gemini.behave = lambda call: clock.advance(90)
    result = env.client.upload_document("new.txt", LONG_TEXT)
    assert result["chunks"] == 120
    assert env.gemini.batches == [100, 20]
    assert len(env.supabase.documents["new.txt"]) == 120


def test_rate_limit_is_retried_for_the_affected_batch_only(demo, clock):
    env = demo()

    def behave(call):
        if call == 2:
            raise ProviderError(429, "Please retry in 30s")

    env.gemini.behave = behave
    assert env.client.upload_document("new.txt", LONG_TEXT)["chunks"] == 120
    assert env.gemini.batches == [100, 20, 20]
    assert 30 <= clock.now <= 60


def test_slow_upload_times_out_without_leaving_a_document(demo, clock, caplog):
    env = demo(demo_upload_timeout_seconds=50.0)
    env.gemini.behave = lambda call: clock.advance(40)
    message = failure(env)
    assert message == f"{uploads.TOO_SLOW} {uploads.NOTHING_SAVED}"
    assert env.supabase.documents == {}
    assert "error=RequestDeadlineExceeded" in log_line(caplog)


def test_endless_rate_limit_stops_at_the_upload_deadline(demo, clock):
    def behave(call):
        raise ProviderError(429, "Please retry in 55s")

    env = demo()
    env.gemini.behave = behave
    assert uploads.TOO_SLOW in failure(env)
    assert clock.now == 240


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ProviderError(429, "quota"), uploads.RATE_LIMITED),
        (ProviderError(400, "bad request"), uploads.EMBEDDING_UNAVAILABLE),
        (type("ReadTimeout", (Exception,), {})("60 s"), uploads.TOO_SLOW),
    ],
)
def test_embedding_errors_have_specific_messages(demo, error, expected):
    def behave(call):
        raise error

    env = demo(llm_max_retries=1)
    env.gemini.behave = behave
    assert failure(env) == f"{expected} {uploads.NOTHING_SAVED}"
    assert env.supabase.documents == {}


# --- other failures ---


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx", "broken.xlsx", "bad.txt"])
def test_unreadable_file_lists_the_supported_types(demo, name):
    message = failure(demo(), name, b"\xff\xfe not a document")
    assert "could not be read" in message
    assert all(suffix in message for suffix in LOADERS)
    assert "DOC_AGENT" not in message and "utf-8" not in message.lower()


@pytest.mark.parametrize("name", ["program.exe", "old.xls", "macro.xlsm"])
def test_unsupported_type_lists_the_supported_types(demo, name):
    message = failure(demo(), name)
    assert "not supported" in message or "unsupported" in message
    assert all(suffix in message for suffix in LOADERS)


def test_size_and_count_limits_have_specific_messages(demo, caplog):
    env = demo(demo_max_upload_mb=1, demo_max_uploaded_documents=0)
    assert "1 MB upload limit" in failure(env, content=b"x" * (1024 * 1024 + 1))
    caplog.clear()
    assert "limit of 0 uploaded documents" in failure(env)
    assert "error=UsageLimitError" in log_line(caplog)


@pytest.mark.parametrize("fail_at", ["sources", "doc_agent_replace_source"])
def test_unavailable_store_is_named(demo, caplog, fail_at):
    env = demo()
    env.supabase.fail[fail_at] = ConnectionError("https://secret.supabase.co refused")
    assert failure(env) == f"{uploads.STORE_UNAVAILABLE} {uploads.NOTHING_SAVED}"
    line = log_line(caplog)
    assert "error=ConnectionError" in line and "stage=store" in line


# --- nothing half-finished stays behind ---


def test_partial_document_is_removed(demo):
    env = demo()
    env.supabase.partial = True
    env.supabase.fail["doc_agent_replace_source"] = RuntimeError("interrupted")
    assert uploads.NOTHING_SAVED in failure(env)
    assert env.supabase.documents == {}


def test_failed_replacement_keeps_the_earlier_copy(demo):
    env = demo()
    env.client.upload_document("new.txt", b"The earlier copy.")

    def behave(call):
        raise ProviderError(400)

    env.gemini.behave = behave
    assert uploads.EARLIER_COPY_KEPT in failure(env)
    assert env.supabase.documents == {"new.txt": ["The earlier copy."]}


def test_failed_cleanup_is_admitted(demo):
    env = demo()
    env.supabase.partial = True
    env.supabase.fail["doc_agent_replace_source"] = RuntimeError("interrupted")
    env.supabase.fail["doc_agent_delete_source"] = RuntimeError("still down")
    assert uploads.CLEANUP_FAILED in failure(env)


def test_chroma_keeps_the_earlier_copy_when_embedding_fails(tmp_path):
    class Embedder(FakeEmbedder):
        broken = False

        def embed(self, texts):
            if self.broken:
                raise errors.LLMError("down")
            return super().embed(texts)

    embedder = Embedder()
    store = ChromaVectorStore(str(tmp_path / "chroma"), embedder, "fake:")
    store.add("a.txt", ["The earlier copy."])
    embedder.broken = True
    with pytest.raises(errors.LLMError):
        store.add("a.txt", ["new"])
    assert [chunk.text for chunk in store.all_chunks()] == ["The earlier copy."]


# --- limits, logging and settings ---


def test_failed_upload_still_counts_and_frees_its_slot(demo):
    env = demo(max_requests_per_session=2, max_concurrent_requests=1)
    env.supabase.fail["doc_agent_replace_source"] = RuntimeError("down")
    for _ in range(2):
        assert uploads.STORE_UNAVAILABLE in failure(env)
    assert "2 questions per visit" in failure(env)


def test_failed_upload_logs_one_line_without_secrets(demo, monkeypatch, caplog):
    secrets = {
        "GEMINI_API_KEY": "gemini-secret-value",
        "ANTHROPIC_API_KEY": "anthropic-secret-value",
        "SUPABASE_API_KEY": "supabase-secret-value",
        "SUPABASE_URL": "https://secret-project.supabase.co",
        "DOC_AGENT_APP_PASSWORD": "password-secret-value",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    leak = " ".join(secrets.values())
    env = demo(app_password=secrets["DOC_AGENT_APP_PASSWORD"])
    content = LONG_TEXT + b" confidential-content"

    def behave(call):
        raise ProviderError(400, leak)

    with caplog.at_level(logging.DEBUG):
        env.gemini.behave = behave
        message = failure(env, "Báo cáo gemini-secret-value.txt", content)
    assert log_line(caplog) == (
        "upload failed: error=LLMError cause=ProviderError stage=embed "
        f'file="Báo cáo ***.txt" bytes={len(content)} chunks=120'
    )
    for text in (message, *caplog.messages):
        assert "confidential-content" not in text
        assert not any(value in text for value in secrets.values())

    caplog.clear()
    env.gemini.behave = lambda call: None
    env.supabase.fail["doc_agent_replace_source"] = RuntimeError(leak)
    message = failure(env, content=content)
    assert "error=RuntimeError cause=none stage=store" in log_line(caplog)
    for text in (message, *caplog.messages):
        assert not any(value in text for value in secrets.values())


def test_file_name_cannot_forge_a_log_line(caplog):
    name = "a\nupload failed: forged" + "x" * 500 + ".txt"
    uploads.log_failed_upload(ValueError("x"), uploads.UploadProgress(), name, 1)
    line = log_line(caplog)
    assert "\n" not in line and len(line) < 300


def test_uploads_outside_demo_mode_keep_their_original_errors(tmp_path, caplog):
    class BrokenStore(InMemoryVectorStore):
        def add(self, source, chunks):
            raise RuntimeError("detail for the developer")

    settings = Settings(checkpoint_db=str(tmp_path / "local.sqlite"))
    app = DocAgentApp(Services(FakeLLM(), BrokenStore()), settings)
    with pytest.raises(RuntimeError, match="detail for the developer"):
        app.upload_document("a.txt", b"text")
    assert "error=RuntimeError" in log_line(caplog)
    app.close()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_upload_timeout_setting(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    name = "DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS"
    monkeypatch.setenv(name, " ")
    assert load_settings().demo_upload_timeout_seconds == 240
    monkeypatch.setenv(name, "300")
    assert load_settings().demo_upload_timeout_seconds == 300
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load_settings()
    assert f"{name}=240\n" in (ROOT / ".env.example").read_text(encoding="utf-8")
