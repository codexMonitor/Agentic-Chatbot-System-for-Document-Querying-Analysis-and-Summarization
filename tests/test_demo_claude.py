"""The hosted demo with Claude for answers and Gemini for embeddings, on stub clients."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from doc_agent import app_service
from doc_agent.api.main import create_app
from doc_agent.app_service import DEMO_SWITCH_NEEDS_PASSWORD, DocAgentApp, shared_app
from doc_agent.config import DEFAULT_DEMO_BANNER, DEMO_BANNER_MODEL_SWITCH, Settings, load_settings
from doc_agent.services import build_services, container, errors
from doc_agent.services.container import available_chat_providers, select_chat_settings
from doc_agent.services.embeddings import GeminiEmbedder
from doc_agent.services.errors import DemoModeError, UsageLimitError
from doc_agent.services.limits import SUMMARY_LIMIT
from doc_agent.services.llm import AnthropicLLM
from doc_agent.services.vectorstore import InMemoryVectorStore
from doc_agent.ui.app import DEMO_UNAVAILABLE, InProcessClient, UIClientError

ROOT = Path(__file__).parents[1]
MODEL = "claude-haiku-5-5"
GEMINI_MODEL = "gemini-3.5-flash-lite"
ENGLISH = "The answer is that the beam energy was 4 MeV, which is stated in the paper [1]."
VIETNAMESE = "Năng lượng của chùm tia là 4 MeV theo tài liệu [1]."


class Overloaded(Exception):
    status_code = 529


class StubClaude:
    """Stands in for `anthropic.Anthropic`; `script` maps a task to its next replies."""

    def __init__(self):
        self.messages = self
        self.calls = []
        self.options = {}
        self.script = {}

    def __call__(self, **options):
        self.options = options
        return self

    def create(self, **request):
        prompt = request["messages"][0]["content"]
        task = prompt.split("\n", 1)[0].removeprefix("### TASK: ")
        self.calls.append((task, request))
        replies = self.script.get(task) or ["qa" if task == "route" else ENGLISH]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="private thoughts"),
                SimpleNamespace(type="text", text=reply),
            ],
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=200,
                output_tokens_details=SimpleNamespace(thinking_tokens=50),
            ),
        )

    def tasks(self):
        return [task for task, _ in self.calls]


class EmbeddingStore(InMemoryVectorStore):
    """Keyword store that also makes the Gemini embedding calls of a real one."""

    def __init__(self, settings):
        super().__init__()
        self.embedded = []
        self._embedder = GeminiEmbedder(settings, client=SimpleNamespace(models=self))

    def embed_content(self, model, contents):
        self.embedded.append(model)
        # Gemini does not report the tokens used.
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0]) for _ in contents], usage_metadata=None
        )

    def add(self, source, chunks):
        self._embedder.embed(chunks)
        super().add(source, chunks)

    def search(self, query, k=4):
        self._embedder.embed([query])
        return super().search(query, k)


@pytest.fixture
def claude(monkeypatch, tmp_path):
    """Configure the demo as the secrets example does, with stubs for every service."""
    import anthropic

    monkeypatch.chdir(tmp_path)
    for name in [name for name in os.environ if name.startswith("DOC_AGENT_")]:
        monkeypatch.delenv(name)
    for name, value in {
        "DOC_AGENT_DEMO_MODE": "true",
        "DOC_AGENT_LLM_PROVIDER": "anthropic",
        "DOC_AGENT_LLM_MODEL": MODEL,
        "DOC_AGENT_EMBEDDING_PROVIDER": "gemini",
        "DOC_AGENT_EMBEDDING_MODEL": "gemini-embedding-001",
        "DOC_AGENT_CHECKPOINT_DB": str(tmp_path / "chat.sqlite"),
        "DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S": "0",
        "ANTHROPIC_API_KEY": "placeholder-anthropic",
        "GEMINI_API_KEY": "placeholder-gemini",
    }.items():
        monkeypatch.setenv(name, value)
    stub = StubClaude()
    monkeypatch.setattr(anthropic, "Anthropic", stub)
    monkeypatch.setattr(container, "_make_store", EmbeddingStore)
    # Only the retry waits: Streamlit's test runner needs the real sleep.
    monkeypatch.setattr(errors, "time", SimpleNamespace(sleep=lambda seconds: None))
    return stub


@pytest.fixture
def app(claude):
    settings = load_settings()
    app = DocAgentApp(build_services(settings), settings)
    app._services.store.add("paper.pdf", ["The beam energy was 4 MeV."])
    yield app
    app.close()


def ask(app, question="What was the beam energy?", thread="t1"):
    return app.chat(thread, question, session_id="s1")


# --- one provider ---


def test_demo_offers_only_the_configured_provider(claude, app):
    assert app.list_providers() == [{"provider": "anthropic", "model": MODEL}]
    for provider, model in (("gemini", None), ("anthropic", "claude-expensive"), (None, "other")):
        with pytest.raises(ValueError, match="cannot be changed"):
            app.chat("t1", "Hello", provider, model, session_id="s1")
    assert claude.calls == []
    assert app.chat("t1", "Hello", "anthropic", session_id="s1")["provider"] == "anthropic"


def test_gemini_demo_does_not_offer_claude(claude):
    settings = Settings(demo_mode=True, llm_provider="gemini", llm_model="gemini-test")
    assert available_chat_providers(settings) == [{"provider": "gemini", "model": "gemini-test"}]


def test_local_use_still_offers_every_configured_provider(claude):
    settings = Settings(llm_provider="anthropic", llm_model="gemini-test")
    names = [item["provider"] for item in available_chat_providers(settings)]
    assert names == ["gemini", "anthropic"]
    assert select_chat_settings(settings, "gemini", "other").llm_model == "other"


# --- the model name ---


@pytest.mark.parametrize(
    ("llm_model", "anthropic_model", "expected"),
    [
        ("claude-test", None, "claude-test"),
        ("claude-test", "claude-explicit", "claude-explicit"),
        # A leftover Gemini name must never be sent to Anthropic.
        ("gemini-3.5-flash-lite", None, MODEL),
        ("", None, MODEL),
    ],
)
def test_claude_model_name(claude, monkeypatch, llm_model, anthropic_model, expected):
    monkeypatch.setenv("DOC_AGENT_LLM_MODEL", llm_model)
    if anthropic_model:
        monkeypatch.setenv("DOC_AGENT_ANTHROPIC_MODEL", anthropic_model)
    assert load_settings().anthropic_model == expected


def test_llm_model_does_not_change_claude_for_other_providers(claude, monkeypatch):
    monkeypatch.setenv("DOC_AGENT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("DOC_AGENT_LLM_MODEL", "claude-test")
    assert load_settings().anthropic_model == MODEL


# --- answers ---


def test_answer_comes_from_claude_with_gemini_embeddings_and_a_cost(claude, app):
    result = ask(app)
    assert isinstance(app._services.llm, AnthropicLLM)
    assert (result["provider"], result["model"]) == ("anthropic", MODEL)
    assert result["answer"] == ENGLISH  # without the thinking block
    assert result["sources"][0]["source"] == "paper.pdf"
    assert claude.tasks() == ["route", "qa"]
    assert claude.options["max_retries"] == 0
    for _, request in claude.calls:
        assert request["model"] == MODEL
        assert request["max_tokens"] == 8192
    assert set(app._services.store.embedded) == {"gemini-embedding-001"}

    usage = result["usage"]
    assert usage["thinking_tokens"] == 100
    assert usage["output_tokens"] == 400
    rates = next(
        row
        for row in json.loads((ROOT / "docs" / "pricing.json").read_text(encoding="utf-8"))
        if row["model"] == MODEL
    )
    expected = (
        2000 * rates["input_usd_per_million"] + 400 * rates["output_usd_per_million"]
    ) / 1_000_000
    assert usage["llm_estimated_cost_usd"] == pytest.approx(expected)
    # Claude's output tokens already include thinking, so it is not charged twice.
    assert usage["llm_estimated_cost_with_thinking_usd"] == pytest.approx(expected)
    assert usage["estimated_cost_usd"] is None  # embedding tokens are not reported


def test_answer_language_is_pinned_and_retried(claude, app):
    app._services.store.add("vi.pdf", ["Năng lượng chùm tia là 4 MeV."])
    claude.script["qa"] = [ENGLISH, VIETNAMESE]
    result = ask(app, "Năng lượng chùm tia là bao nhiêu?")
    assert result["answer"] == VIETNAMESE
    assert result["usage"]["language_retries"] == 1
    prompts = [request["messages"][0]["content"] for task, request in claude.calls if task == "qa"]
    assert len(prompts) == 2
    assert all(prompt.endswith("\nTrả lời bằng tiếng Việt.") for prompt in prompts)


def test_overload_is_retried(claude, app):
    claude.script["qa"] = [Overloaded(), Overloaded(), ENGLISH]
    result = ask(app)
    assert result["answer"] == ENGLISH
    assert result["usage"]["retries"] == 2


def test_key_and_billing_problems_are_hidden_from_visitors(claude, app, caplog):
    class Unauthorized(Exception):
        status_code = 401

    claude.script["route"] = [Unauthorized("placeholder-anthropic")]
    client = InProcessClient(app, session_id="s1")
    with pytest.raises(UIClientError) as error:
        client.chat("t1", "What was the beam energy?")
    assert str(error.value) == DEMO_UNAVAILABLE
    assert any("Anthropic authentication failed" in line for line in caplog.messages)
    assert not any("placeholder-anthropic" in line for line in caplog.messages)


# --- summaries ---


def test_summary_uses_claude_and_pins_the_document_language(claude, app):
    app._services.store.add("vi.pdf", ["Tài liệu này mô tả hệ thống đo năng lượng."] * 3)
    app._services.store.delete("paper.pdf")
    claude.script |= {
        "route": ["summarize"],
        "summarize_chunk": [Overloaded(), "Một phần."],
        "summarize_reduce": ["Toàn bộ."],
    }
    result = ask(app, "Summarize the document")
    assert result["answer"] == "Toàn bộ."
    assert result["failed_chunks"] == 0
    usage = result["usage"]
    assert usage["retries"] == 1
    assert usage["thinking_tokens"] == 50 * 5  # router, three parts and the merge
    # No embeddings are needed, so the total cost is known.
    assert usage["estimated_cost_usd"] > 0
    for task, request in claude.calls:
        assert request["max_tokens"] == 8192
        if task.startswith("summarize"):
            assert "Viết bản tóm tắt bằng tiếng Việt." in request["messages"][0]["content"]


def test_summary_survives_parts_that_stay_overloaded(claude, app, monkeypatch):
    monkeypatch.setattr(app._services.llm, "_max_retries", 1)
    app._services.store.add("paper.pdf", ["The beam energy was 4 MeV."] * 2)
    claude.script |= {"route": ["summarize"], "summarize_chunk": [Overloaded()]}
    result = ask(app, "Summarize the document")
    assert result["failed_chunks"] == 2
    assert "unavailable" in result["answer"]


# --- user interface ---


def test_demo_page_shows_claude_without_a_choice(claude, monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    settings = load_settings()
    app = shared_app(settings)
    app._services.store.add("paper.pdf", ["The beam energy was 4 MeV."])
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    assert not at.selectbox
    assert f"anthropic / {MODEL}" in [item.value for item in at.sidebar.caption]
    assert at.main.caption[0].value == settings.demo_banner_text

    at.chat_input[0].set_value("What was the beam energy?").run()
    assert not at.exception
    captions = [item.value for item in at.caption]
    assert f"Model: anthropic / {MODEL}" in captions
    details = next(text for text in captions if text.startswith("LLM calls"))
    assert "Estimated cost: $0.0" in details and "(without embeddings)" in details
    app.close()
    app_service._shared_apps.pop(settings)


# --- choosing the model ---

BOTH = [
    {"provider": "gemini", "model": GEMINI_MODEL},
    {"provider": "anthropic", "model": MODEL},
]


class StubGemini:
    """Stands in for the Gemini chat client."""

    def __init__(self):
        self.models = self
        self.calls = []
        self.intent = "qa"

    def generate_content(self, model, contents, config=None):
        self.calls.append(model)
        route = contents.startswith("### TASK: route")
        return SimpleNamespace(
            text=self.intent if route else ENGLISH,
            usage_metadata=SimpleNamespace(
                prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=50
            ),
        )


@pytest.fixture
def gemini(claude, monkeypatch):
    stub = StubGemini()
    monkeypatch.setattr("doc_agent.services.llm.make_gemini_client", lambda settings: stub)
    return stub


@pytest.fixture
def switch(gemini, monkeypatch, tmp_path):
    """Build the demo with the model choice allowed; later settings override these."""
    apps = []

    def build(**environment):
        for name, value in {
            "DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH": "true",
            "DOC_AGENT_APP_PASSWORD": "a-password",
            "DOC_AGENT_CHECKPOINT_DB": str(tmp_path / f"switch{len(apps)}.sqlite"),
            **environment,
        }.items():
            monkeypatch.setenv(name, value)
        settings = load_settings()
        app = DocAgentApp(build_services(settings), settings)
        app._services.store.add("paper.pdf", ["The beam energy was 4 MeV."])
        apps.append(app)
        return app

    yield build
    for app in apps:
        app.close()


def choose(app, provider, thread="t1", question="What was the beam energy?", unlocked="s1"):
    return app.chat(thread, question, provider, session_id="s1", unlocked_session=unlocked)


def test_switch_is_off_by_default(switch, gemini):
    app = switch(DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH="")
    assert load_settings().demo_allow_model_switch is False
    assert load_settings().demo_notice == DEFAULT_DEMO_BANNER
    assert app.list_providers("s1") == [{"provider": "anthropic", "model": MODEL}]
    with pytest.raises(ValueError, match="cannot be changed"):
        choose(app, "gemini")
    assert gemini.calls == []


def test_switch_without_a_password_is_ignored_with_a_warning(switch, gemini, caplog):
    app = switch(DOC_AGENT_APP_PASSWORD="")
    assert DEMO_SWITCH_NEEDS_PASSWORD in caplog.messages
    assert load_settings().demo_notice == DEFAULT_DEMO_BANNER
    assert app.list_providers("s1") == [{"provider": "anthropic", "model": MODEL}]
    with pytest.raises(ValueError, match="cannot be changed"):
        choose(app, "gemini")
    assert gemini.calls == []


def test_switch_needs_a_visitor_who_passed_the_password(switch, gemini, caplog):
    app = switch()
    assert DEMO_SWITCH_NEEDS_PASSWORD not in caplog.messages
    assert app.list_providers() == [{"provider": "anthropic", "model": MODEL}]
    with pytest.raises(ValueError, match="cannot be changed"):
        choose(app, "gemini", unlocked=None)
    with pytest.raises(DemoModeError):
        app.chat("t1", "Hello", "gemini", unlocked_session="s1")  # no session
    with TestClient(create_app(app._services, app._settings)) as api:
        response = api.post(
            "/chat", json={"thread_id": "t", "message": "Hello", "provider": "gemini"}
        )
        assert response.status_code == 400
        assert api.get("/providers").json()["providers"] == app.list_providers()
    assert gemini.calls == []


def test_unlocked_visitor_can_use_both_providers(switch, gemini, claude):
    app = switch()
    client = InProcessClient(app, session_id="s1", unlocked=True)
    assert client.list_providers() == BOTH
    result = client.chat("t1", "What was the beam energy?", "gemini")
    assert (result["provider"], result["model"]) == ("gemini", GEMINI_MODEL)
    assert set(gemini.calls) == {GEMINI_MODEL}
    assert claude.calls == []
    # The same conversation goes on with the other model, which is also the default.
    for provider in ("anthropic", None):
        result = client.chat("t1", "What was the beam energy?", provider)
        assert (result["provider"], result["model"]) == ("anthropic", MODEL)
    assert len(client.get_thread("t1")["messages"]) == 6


@pytest.mark.parametrize(
    ("environment", "gemini_model", "claude_model"),
    [
        ({}, GEMINI_MODEL, MODEL),
        ({"DOC_AGENT_GEMINI_MODEL": "gemini-other"}, "gemini-other", MODEL),
        # The other way round: one Gemini name, and Claude's own setting.
        ({"DOC_AGENT_LLM_MODEL": "gemini-x"}, "gemini-x", MODEL),
        (
            {"DOC_AGENT_LLM_PROVIDER": "gemini", "DOC_AGENT_LLM_MODEL": "gemini-x"},
            "gemini-x",
            MODEL,
        ),
    ],
)
def test_each_provider_gets_its_own_model(switch, environment, gemini_model, claude_model):
    app = switch(**environment)
    models = {item["provider"]: item["model"] for item in app.list_providers("s1")}
    assert models == {"gemini": gemini_model, "anthropic": claude_model}
    for thread, (provider, model) in enumerate(models.items()):
        assert choose(app, provider, f"t{thread}")["model"] == model


def test_cost_and_thinking_tokens_for_both_providers(switch):
    app = switch()
    prices = {
        row["model"]: (row["input_usd_per_million"], row["output_usd_per_million"])
        for row in json.loads((ROOT / "docs" / "pricing.json").read_text(encoding="utf-8"))
    }
    for provider, model in (("gemini", GEMINI_MODEL), ("anthropic", MODEL)):
        usage = choose(app, provider, provider)["usage"]
        price_in, price_out = prices[model]
        cost = (2000 * price_in + 400 * price_out) / 1_000_000
        assert usage["thinking_tokens"] == 100
        assert usage["output_tokens"] == 400
        assert usage["llm_estimated_cost_usd"] == pytest.approx(cost)
        # Gemini reports thinking on top of its output tokens; Claude includes it.
        extra = 100 * price_out / 1_000_000 if provider == "gemini" else 0
        assert usage["llm_estimated_cost_with_thinking_usd"] == pytest.approx(cost + extra)


@pytest.mark.parametrize(
    ("missing", "provider", "default"),
    [("GEMINI", "gemini", "anthropic"), ("ANTHROPIC", "anthropic", "gemini")],
)
def test_provider_without_a_key_is_not_offered_and_rejected(
    switch, monkeypatch, missing, provider, default
):
    app = switch(
        DOC_AGENT_LLM_PROVIDER=default,
        DOC_AGENT_LLM_MODEL=MODEL if default == "anthropic" else GEMINI_MODEL,
    )
    monkeypatch.setenv(f"{missing}_API_KEY", " ")
    assert [item["provider"] for item in app.list_providers("s1")] == [default]
    with pytest.raises(ValueError, match=f"{missing}_API_KEY is missing"):
        choose(app, provider)
    assert choose(app, default)["provider"] == default


def test_switch_does_not_allow_other_models_or_providers(switch, claude, gemini):
    app = switch()
    for provider, model in (
        ("fake", None),
        ("unknown", None),
        ("gemini", "gemini-expensive"),
        ("anthropic", "claude-expensive"),
        (None, "claude-expensive"),
    ):
        with pytest.raises(ValueError):
            app.chat("t1", "Hello", provider, model, session_id="s1", unlocked_session="s1")
    assert claude.calls == gemini.calls == []


def test_limits_cover_both_providers_together(switch, claude, gemini):
    app = switch(DOC_AGENT_MAX_REQUESTS_PER_SESSION="2", DOC_AGENT_MAX_QUESTION_CHARS="100")
    for provider in ("gemini", "anthropic"):
        with pytest.raises(UsageLimitError, match="under 100 characters"):
            choose(app, provider, question="x" * 101)
        choose(app, provider, provider)
    calls = len(claude.calls) + len(gemini.calls)
    for provider in ("gemini", "anthropic"):
        with pytest.raises(UsageLimitError, match="2 questions per visit"):
            choose(app, provider, provider)
    assert len(claude.calls) + len(gemini.calls) == calls


def test_summary_limit_covers_both_providers_together(switch, claude, gemini):
    app = switch(DOC_AGENT_MAX_SUMMARIES_PER_DAY="1")
    claude.script["route"] = ["summarize"]
    gemini.intent = "summarize"
    question = "Summarize the document"
    assert choose(app, "gemini", "a", question)["answer"] != SUMMARY_LIMIT
    for provider in ("anthropic", "gemini"):
        assert choose(app, provider, f"b-{provider}", question)["answer"] == SUMMARY_LIMIT


def test_notice_names_both_providers_unless_reworded(switch, monkeypatch):
    switch()
    assert load_settings().demo_notice == DEMO_BANNER_MODEL_SWITCH
    monkeypatch.setenv("DOC_AGENT_DEMO_BANNER_TEXT", "Reworded.")
    assert load_settings().demo_notice == "Reworded."


@pytest.mark.parametrize(("default", "other"), [("anthropic", "gemini"), ("gemini", "anthropic")])
def test_page_offers_both_models_after_the_password(switch, default, other):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    models = {"anthropic": MODEL, "gemini": GEMINI_MODEL}
    switch(DOC_AGENT_LLM_PROVIDER=default, DOC_AGENT_LLM_MODEL=models[default])
    settings = load_settings()
    app = shared_app(settings)
    app._services.store.add("paper.pdf", ["The beam energy was 4 MeV."])
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not at.selectbox  # nothing before the password
    assert at.main.caption[0].value == DEMO_BANNER_MODEL_SWITCH
    at.text_input[0].set_value("a-password")
    at.button[0].click().run()
    assert not at.exception
    (selector,) = at.selectbox
    assert selector.options == [f"gemini / {GEMINI_MODEL}", f"anthropic / {MODEL}"]
    assert selector.value == default

    for provider in (default, other):
        at.selectbox[0].set_value(provider).run()
        at.chat_input[0].set_value("What was the beam energy?").run()
        assert not at.exception and not at.warning
        captions = [item.value for item in at.caption]
        assert f"Model: {provider} / {models[provider]}" in captions
        details = [text for text in captions if text.startswith("LLM calls")][-1]
        assert "Estimated cost: $0.0" in details
    app.close()
    app_service._shared_apps.pop(settings)
