"""Entry file for the hosted demo: the existing UI in embedded mode. See README, "Hosting"."""

import os
import sys
from pathlib import Path

# The host installs requirements.txt only, so the package is imported straight from src/.
_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_SECRET_NAMES = {
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "SUPABASE_URL",
    "SUPABASE_API_KEY",
    "LANGSMITH_TRACING",
}


def load_secrets() -> None:
    """Copy this app's Streamlit secrets to the environment; without any, keep the environment."""
    import streamlit as st

    try:
        secrets = {name: st.secrets[name] for name in st.secrets}
    except FileNotFoundError:
        return
    for name, value in secrets.items():
        if name.startswith("DOC_AGENT_") or name in _SECRET_NAMES:
            os.environ[name] = str(value)


def run() -> None:
    """Start the document assistant in this process, without a separate API server."""
    load_secrets()
    os.environ["DOC_AGENT_MODE"] = "embedded"
    from doc_agent.ui.app import main

    main()


if __name__ == "__main__":
    run()
