import importlib
import runpy
import socket
from pathlib import Path

from doc_agent.config import Settings
from doc_agent.graph import build_graph
from doc_agent.services import Services
from doc_agent.services.llm import FakeLLM
from doc_agent.services.vectorstore import InMemoryVectorStore


def test_studio_graph_imports_offline_without_application_checkpointer(monkeypatch, tmp_path):
    monkeypatch.setenv("DOC_AGENT_LLM_PROVIDER", "fake")
    monkeypatch.setenv("DOC_AGENT_VECTOR_STORE", "memory")
    monkeypatch.setenv("DOC_AGENT_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("DOC_AGENT_PERSIST_DIR", str(tmp_path / "store"))

    studio = importlib.import_module("doc_agent.studio")

    assert studio.graph.checkpointer is None
    result = studio.graph.invoke(
        {"messages": [("user", "Hello!")]}, {"configurable": {"thread_id": "studio-test"}}
    )
    assert result["intent"] == "chat"


def test_graph_export_uses_fake_services_offline(monkeypatch, tmp_path):
    def reject_network(*args, **kwargs):
        raise AssertionError("Graph export attempted network access")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setenv("DOC_AGENT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("DOC_AGENT_VECTOR_STORE", "supabase")
    script = Path(__file__).resolve().parents[1] / "scripts" / "export_graph.py"
    main = runpy.run_path(str(script))["main"]
    output = tmp_path / "graph.mmd"
    assert main(output) == 0
    expected = build_graph(
        Services(llm=FakeLLM(), store=InMemoryVectorStore()), Settings(), checkpointer=None
    )
    assert output.read_text(encoding="utf-8") == expected.get_graph().draw_mermaid()
