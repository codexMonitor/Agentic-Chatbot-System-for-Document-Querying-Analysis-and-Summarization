import ast
import logging
from pathlib import Path

import pytest

from doc_agent.config import Settings, load_settings
from doc_agent.graph import build_graph, memory_checkpointer
from doc_agent.logging_config import configure_logging
from doc_agent.services import Services
from doc_agent.services.errors import LLMError
from doc_agent.services.llm import FakeLLM
from doc_agent.services.vectorstore import InMemoryVectorStore


@pytest.fixture(autouse=True)
def restore_logger():
    logger = logging.getLogger("doc_agent")
    old_level = logger.level
    old_handlers = list(logger.handlers)
    yield
    for handler in list(logger.handlers):
        if handler not in old_handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(old_level)


@pytest.mark.parametrize(("name", "expected"), [("debug", logging.DEBUG), ("ERROR", logging.ERROR)])
def test_configured_level_is_honored(monkeypatch, tmp_path, capsys, name, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOC_AGENT_LOG_LEVEL", name)
    configure_logging(load_settings().log_level)
    logger = logging.getLogger("doc_agent")
    assert logger.level == expected
    logger.info("info message")
    logger.error("error message")
    output = capsys.readouterr().err
    assert ("info message" in output) == (expected <= logging.INFO)
    assert "error message" in output


def test_invalid_level_is_reported():
    with pytest.raises(ValueError, match="DOC_AGENT_LOG_LEVEL"):
        configure_logging("invalid")


def test_fake_run_logs_neither_key_nor_document(monkeypatch, caplog):
    key = "fake-key-value-for-log-check"
    content = "private document text for log check"
    monkeypatch.setenv("GEMINI_API_KEY", key)

    class FailingFake(FakeLLM):
        def invoke(self, prompt):
            raise LLMError(f"failure {key}: {content}")

    store = InMemoryVectorStore()
    store.add("notes.txt", [content])
    graph = build_graph(Services(llm=FailingFake(), store=store), Settings(), memory_checkpointer())
    with caplog.at_level(logging.INFO):
        graph.invoke(
            {"messages": [("user", "What is in the document?")]},
            {"configurable": {"thread_id": "test"}},
        )
    assert "failed" in caplog.text
    assert key not in caplog.text
    assert content not in caplog.text


def test_no_bare_except_in_project_python():
    root = Path(__file__).resolve().parents[1]
    for directory in ("src", "tests", "scripts"):
        for path in (root / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            assert not any(
                isinstance(node, ast.ExceptHandler) and node.type is None for node in ast.walk(tree)
            ), f"bare except in {path}"
