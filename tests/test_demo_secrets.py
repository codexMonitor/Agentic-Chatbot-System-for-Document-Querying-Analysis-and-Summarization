"""Hosted demo settings, loaded the way the host does: from secrets.toml or the environment."""

import json
import os
from pathlib import Path

import pytest

from doc_agent import app_service
from doc_agent.app_service import DEMO_SEED_PROTECTED
from doc_agent.config import load_settings
from doc_agent.services import container
from doc_agent.services.errors import DemoModeError
from doc_agent.services.vectorstore import InMemoryVectorStore

pytest.importorskip("streamlit.testing.v1")

ROOT = Path(__file__).parents[1]
NAME = "DOC_AGENT_DEMO_SEED_DOCUMENTS"
PAPER = "2611.13436v1.pdf"
DOCUMENTS = {PAPER, "a.pdf", "b.pdf", "none.pdf"}
PASSWORD = "a-password"
BASE = {
    "DOC_AGENT_DEMO_MODE": "true",
    "DOC_AGENT_DEMO_ALLOW_UPLOADS": "true",
    "DOC_AGENT_APP_PASSWORD": PASSWORD,
    "DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S": "0",
}
# The value set on the host (None: no such line), and the documents it protects.
CASES = [
    (None, {PAPER}),
    ("", set()),
    ("none.pdf", {"none.pdf"}),
    ("a.pdf;b.pdf", {"a.pdf", "b.pdf"}),
]


class Host:
    """Stands in for the host: one store that outlives restarts, and editable settings."""

    def __init__(self, path, folder, monkeypatch):
        self.path = path
        self.monkeypatch = monkeypatch
        self.base = {**BASE, "DOC_AGENT_CHECKPOINT_DB": str(folder / "chat.sqlite")}
        self.store = InMemoryVectorStore()
        for name in DOCUMENTS:
            self.store.add(name, ["Scrum organizes work into sprints."])
        self.secrets_file = folder / "secrets.toml"

    def configure(self, value, **extra):
        values = {**self.base, **extra} | ({} if value is None else {NAME: value})
        if self.path == "environment":
            for name in [name for name in os.environ if name.startswith("DOC_AGENT_")]:
                self.monkeypatch.delenv(name)
            for name, item in values.items():
                self.monkeypatch.setenv(name, item)
            return
        lines = [f"{name} = {json.dumps(item)}" for name, item in values.items()]
        self.secrets_file.write_text("\n".join(lines), encoding="utf-8")
        import streamlit

        # What Streamlit's file watcher does when the Secrets box is saved.
        streamlit.secrets._reset()

    def open_page(self):
        from streamlit.testing.v1 import AppTest

        return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()


@pytest.fixture(params=["secrets", "environment"])
def host(request, monkeypatch, tmp_path):
    import streamlit
    from streamlit import config
    from streamlit.runtime.secrets import Secrets

    monkeypatch.chdir(tmp_path)
    # Streamlit writes to os.environ directly, so restore all of it afterwards.
    saved = dict(os.environ)
    for name in [name for name in os.environ if name.startswith("DOC_AGENT_")]:
        monkeypatch.delenv(name)
    host = Host(request.param, tmp_path, monkeypatch)
    # Streamlit's own parser on a real file. The environment path has no such file.
    secrets = Secrets()
    read_option = config.get_option
    files = [str(host.secrets_file)]
    monkeypatch.setattr(
        config, "get_option", lambda key: files if key == "secrets.files" else read_option(key)
    )
    monkeypatch.setattr(Secrets, "_maybe_install_file_watchers", lambda self: None)
    monkeypatch.setattr(streamlit, "secrets", secrets)
    monkeypatch.setattr(container, "_make_store", lambda settings: host.store)
    apps = {}
    monkeypatch.setattr(app_service, "_shared_apps", apps)
    yield host
    for app in apps.values():
        app.close()
    os.environ.clear()
    os.environ.update(saved)


def enter_password(at):
    at.text_input[0].set_value(PASSWORD)
    at.button[0].click().run()
    assert not at.exception
    return at


def delete_buttons(at):
    """Map each document that has a delete button to that button."""
    found = {button.help.removeprefix("Delete "): button for button in at.button if button.help}
    return {name: button for name, button in found.items() if name in DOCUMENTS}


@pytest.mark.parametrize(("value", "protected"), CASES)
def test_only_the_configured_documents_are_protected(host, value, protected):
    host.configure(value)
    at = enter_password(host.open_page())
    assert set(load_settings().demo_seed_documents) == protected

    # The page: protected documents have no button, and every other one can be deleted.
    assert delete_buttons(at).keys() == DOCUMENTS - protected
    (app,) = app_service._shared_apps.values()
    for name in sorted(DOCUMENTS - protected):
        delete_buttons(at)[name].click().run()
        assert not at.exception and not at.error
        assert name not in host.store.sources()
    assert set(host.store.sources()) == protected

    # The facade, whatever the page shows.
    text = b"Kanban limits work in progress."
    for name in sorted(DOCUMENTS):
        host.store.add(name, ["Scrum organizes work into sprints."])
        if name in protected:
            with pytest.raises(DemoModeError, match=DEMO_SEED_PROTECTED):
                app.delete_document(name, unlocked_session="s1")
            with pytest.raises(DemoModeError, match=DEMO_SEED_PROTECTED):
                app.upload_document(name, text, unlocked_session="s1")
        else:
            assert app.delete_document(name, unlocked_session="s1") == 1


@pytest.mark.parametrize("value", ["", "none.pdf"])
def test_unprotected_paper_can_be_replaced(host, value):
    host.configure(value, DOC_AGENT_DEMO_MAX_UPLOADED_DOCUMENTS="4")
    host.store.delete(PAPER)
    host.store.add("2611.13436v1.txt", ["Scrum organizes work into sprints."])
    enter_password(host.open_page())
    (app,) = app_service._shared_apps.values()
    app.upload_document("2611.13436v1.txt", b"Kanban limits work.", unlocked_session="s1")
    assert "Kanban limits work." in [chunk.text for chunk in host.store.all_chunks()]


def test_open_page_follows_a_changed_setting(host):
    """The reported bug: the page saw the new setting, but its session kept the old facade."""
    host.configure(None)
    at = enter_password(host.open_page())
    assert PAPER not in delete_buttons(at)

    host.configure("")
    at.run()
    delete_buttons(at)[PAPER].click().run()
    assert not at.exception
    assert [item.value for item in at.error] == []
    assert PAPER not in host.store.sources()

    # Protection that is switched back on applies to the open page too.
    host.store.add(PAPER, ["Scrum organizes work into sprints."])
    host.configure(None)
    at.run()
    assert PAPER not in delete_buttons(at)


def test_open_page_can_still_chat_after_a_changed_setting(host):
    host.configure(None)
    at = enter_password(host.open_page())
    at.chat_input[0].set_value("What is Scrum?").run()
    assert len(at.chat_message) == 2

    # The new facade does not know the old conversation, so the page starts another one.
    host.configure("none.pdf")
    at.run()
    assert not at.chat_message
    at.chat_input[0].set_value("What is Scrum?").run()
    assert not at.exception and not at.warning and not at.error
    assert len(at.chat_message) == 2
    # Without further changes the conversation goes on.
    at.chat_input[0].set_value("What does Scrum organize?").run()
    assert len(at.chat_message) == 4


def test_turning_demo_mode_on_applies_to_an_open_page(host):
    host.configure("", DOC_AGENT_DEMO_MODE="false")
    at = enter_password(host.open_page())
    assert at.chat_input[0].placeholder == "Ask a question about your documents"
    host.configure("", DOC_AGENT_MAX_REQUESTS_PER_DAY="0")
    at.run()
    at.chat_input[0].set_value("What is Scrum?").run()
    assert "limit of questions for today" in at.warning[0].value


@pytest.mark.parametrize("host", ["secrets"], indirect=True)
def test_langsmith_secrets_reach_the_environment(host):
    """Streamlit itself exports them: the entry file copies only the tracing switch."""
    names = ("LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT", "LANGSMITH_API_KEY")
    for name in names:
        os.environ.pop(name, None)
    host.configure(None, **{name: f"test-{name}" for name in names})
    host.open_page()
    assert [os.environ.get(name) for name in names] == [f"test-{name}" for name in names]
    assert os.environ["LANGSMITH_TRACING"] == "false"
