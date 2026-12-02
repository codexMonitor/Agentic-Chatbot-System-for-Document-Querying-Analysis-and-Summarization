import argparse
import sys
from pathlib import Path

from doc_agent.config import load_settings
from doc_agent.graph import build_graph
from doc_agent.logging_config import configure_logging
from doc_agent.services import build_services
from doc_agent.services.errors import IndexMismatchError, LLMError
from doc_agent.services.ingestion import ingest_file


def _use_utf8_output() -> None:
    # Windows consoles/pipes default to a legacy code page that cannot print Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Run the interactive document assistant command-line interface."""
    _use_utf8_output()
    parser = argparse.ArgumentParser(prog="doc-agent", description="Chat with your documents.")
    parser.add_argument("files", nargs="*", type=Path, help="documents to ingest")
    parser.add_argument(
        "--thread",
        default="cli",
        help="conversation id; reuse it to continue an earlier conversation (default: cli)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="retained for compatibility"
    )
    args = parser.parse_args(argv)

    return _run(args)


def _run(args: argparse.Namespace) -> int:
    settings = load_settings()
    configure_logging(settings.log_level)
    try:
        services = build_services(settings)
    except (LLMError, IndexMismatchError) as error:
        print(f"! {error}")
        return 1
    for path in args.files:
        try:
            count = ingest_file(
                path,
                services.store,
                settings.summarize_chunk_size or settings.chunk_size,
                settings.chunk_overlap,
                max_upload_mb=settings.max_upload_mb,
                max_table_rows=settings.max_table_rows,
                max_table_cells=settings.max_table_cells,
                include_hidden_sheets=settings.include_hidden_sheets,
            )
        except (OSError, ValueError, LLMError) as error:
            print(f"! skipped {path}: {error}")
            continue
        print(f"ingested {path.name}: {count} chunks")

    graph = build_graph(services, settings)
    config = {"configurable": {"thread_id": args.thread}}
    try:
        _chat_loop(graph, config)
    finally:
        connection = getattr(graph.checkpointer, "conn", None)
        if connection is not None:
            connection.close()
    return 0


def _chat_loop(graph, config: dict) -> None:
    while True:
        try:
            question = input("you> ").strip()
        except EOFError:
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        result = graph.invoke({"messages": [("user", question)]}, config)
        print(f"[{result['intent']}] {result['answer']}")
        sources = result.get("sources") or []
        if sources:
            print("Sources:")
            for item in sources:
                print(f"[{item['n']}] {item['source']}#{item['position']}")
