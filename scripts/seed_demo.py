"""Load the public demo's documents into the configured store. Run locally, never on the host."""

import argparse
import sys
from pathlib import Path

from doc_agent.config import Settings, load_settings
from doc_agent.services import build_services
from doc_agent.services.errors import IndexMismatchError, LLMError
from doc_agent.services.ingestion import LOADERS, ingest_file

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "eval" / "docs" / "2611.13436v1.pdf"


def find_files(paths: list[Path]) -> list[Path]:
    """Expand folders to their supported files, rejecting names that would replace each other."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted(item for item in path.iterdir() if item.suffix.lower() in LOADERS)
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"not found: {path}")
    if not files:
        raise ValueError("no supported documents found")
    if len({file.name for file in files}) != len(files):
        raise ValueError("two files have the same name, so one would replace the other")
    return files


def check_settings(settings: Settings) -> None:
    """Refuse configurations in which seeding is unsafe or useless."""
    if settings.demo_mode:
        raise ValueError(
            "DOC_AGENT_DEMO_MODE is on. Seeding must not run on the host; turn it off locally."
        )
    if settings.vector_store == "memory":
        raise ValueError("the memory store is lost on exit; set DOC_AGENT_VECTOR_STORE=supabase")
    if settings.vector_store == "supabase" and settings.embedding_provider == "fake":
        raise ValueError("Supabase needs real embeddings; set DOC_AGENT_EMBEDDING_PROVIDER=gemini")


def main(argv: list[str] | None = None) -> int:
    """Ingest the given files or folders, replacing earlier copies, and report chunk counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_FILE],
        help="files or folders to load (default: the public evaluation paper only)",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        settings = load_settings()
        check_settings(settings)
        files = find_files(args.paths)
        store = build_services(settings).store
        total = 0
        for path in files:
            # Adding a source replaces its earlier chunks, so running this again is safe.
            count = ingest_file(
                path,
                store,
                settings.summarize_chunk_size or settings.chunk_size,
                settings.chunk_overlap,
                max_upload_mb=settings.max_upload_mb,
                max_table_rows=settings.max_table_rows,
                max_table_cells=settings.max_table_cells,
                include_hidden_sheets=settings.include_hidden_sheets,
            )
            total += count
            print(f"{path.name}: {count} chunks")
        print(f"Loaded {total} chunks from {len(files)} file(s) into '{settings.vector_store}'.")
        unlisted = [path.name for path in files if not settings.is_seed_document(path.name)]
        # An empty list means that the owner chose to protect nothing.
        if unlisted and settings.demo_seed_documents:
            names = ";".join([*settings.demo_seed_documents, *unlisted])
            print(
                "WARNING: these documents are not protected if the demo allows uploads: "
                + ", ".join(unlisted)
                + ". Add this line to the app's Secrets and to your local settings:\n"
                + f'DOC_AGENT_DEMO_SEED_DOCUMENTS = "{names}"'
            )
        print("Documents visitors will see: " + ", ".join(store.sources()))
    except (OSError, ValueError, LLMError, IndexMismatchError) as error:
        print(f"! {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
