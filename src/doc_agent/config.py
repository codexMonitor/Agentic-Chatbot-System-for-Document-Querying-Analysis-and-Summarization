import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MAX_UPLOAD_MB = 20
DEFAULT_MAX_TABLE_ROWS = 20_000
DEFAULT_MAX_TABLE_CELLS = 200_000


@dataclass(frozen=True)
class Settings:
    """Validated application settings loaded from environment variables and `.env`."""

    log_level: str = "INFO"
    llm_provider: str = "fake"
    llm_model: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    embedding_provider: str = "fake"
    embedding_model: str = ""
    vector_store: str = "memory"
    persist_dir: str = ".doc_agent_data"
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_table_rows: int = DEFAULT_MAX_TABLE_ROWS
    max_table_cells: int = DEFAULT_MAX_TABLE_CELLS
    include_hidden_sheets: bool = False
    # Empty means `<persist_dir>/checkpoints.sqlite`.
    checkpoint_db: str = ""
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 4
    chat_timeout_s: float = 120.0
    summarize_timeout_s: float = 600.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 8
    summarize_workers: int = 2
    summarize_group_size: int = 16
    summarize_retry_pause_s: float = 20.0
    summarize_chunk_size: int | None = None
    min_chunk_chars: int = 0
    summarize_sample_ratio: float = 1.0
    summarize_skip_references: bool = True
    # Recent messages shown to the follow-up rewrite step; 0 turns rewriting off.
    rewrite_history_turns: int = 4
    ui_mode: str = "embedded"
    api_url: str = "http://127.0.0.1:8000"
    ui_timeout_s: float = 660.0

    @property
    def checkpoint_path(self) -> Path:
        """Resolve the configured SQLite checkpoint path."""
        if self.checkpoint_db:
            return Path(self.checkpoint_db)
        return Path(self.persist_dir) / "checkpoints.sqlite"


def load_settings() -> Settings:
    """Load UTF-8 dotenv settings, with process environment values taking precedence."""
    # Variables already set in the real environment always win over `.env`.
    load_dotenv(Path.cwd() / ".env", override=False, encoding="utf-8")
    defaults = Settings()
    env = os.environ
    summarize_timeout_s = float(
        env.get("DOC_AGENT_SUMMARIZE_TIMEOUT_S", defaults.summarize_timeout_s)
    )
    ui_timeout_s = float(env.get("DOC_AGENT_UI_TIMEOUT_S", max(660.0, summarize_timeout_s + 60.0)))
    include_hidden_sheets = env.get("DOC_AGENT_INCLUDE_HIDDEN_SHEETS", "false").strip().lower()
    if include_hidden_sheets not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        raise ValueError("DOC_AGENT_INCLUDE_HIDDEN_SHEETS must be a boolean")
    summarize_chunk_size_raw = env.get("DOC_AGENT_SUMMARIZE_CHUNK_SIZE", "").strip()
    summarize_chunk_size = int(summarize_chunk_size_raw) if summarize_chunk_size_raw else None
    min_chunk_chars = int(env.get("DOC_AGENT_MIN_CHUNK_CHARS", defaults.min_chunk_chars))
    summarize_sample_ratio = float(
        env.get("DOC_AGENT_SUMMARIZE_SAMPLE_RATIO", defaults.summarize_sample_ratio)
    )
    summarize_retry_pause_s = float(
        env.get("DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S", defaults.summarize_retry_pause_s)
    )
    if not math.isfinite(summarize_retry_pause_s) or summarize_retry_pause_s < 0:
        raise ValueError("DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S must be finite and not negative")
    if summarize_chunk_size is not None and summarize_chunk_size <= 0:
        raise ValueError("DOC_AGENT_SUMMARIZE_CHUNK_SIZE must be positive")
    if min_chunk_chars < 0:
        raise ValueError("DOC_AGENT_MIN_CHUNK_CHARS must not be negative")
    if not 0 < summarize_sample_ratio <= 1:
        raise ValueError("DOC_AGENT_SUMMARIZE_SAMPLE_RATIO must be greater than 0 and at most 1")
    skip_references = (
        env.get("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", str(defaults.summarize_skip_references))
        .strip()
        .lower()
    )
    if skip_references not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        raise ValueError("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES must be a boolean")
    return Settings(
        log_level=env.get("DOC_AGENT_LOG_LEVEL", defaults.log_level),
        llm_provider=env.get("DOC_AGENT_LLM_PROVIDER", defaults.llm_provider),
        llm_model=env.get("DOC_AGENT_LLM_MODEL", defaults.llm_model),
        anthropic_model=env.get("DOC_AGENT_ANTHROPIC_MODEL", defaults.anthropic_model),
        embedding_provider=env.get("DOC_AGENT_EMBEDDING_PROVIDER", defaults.embedding_provider),
        embedding_model=env.get("DOC_AGENT_EMBEDDING_MODEL", defaults.embedding_model),
        vector_store=env.get("DOC_AGENT_VECTOR_STORE", defaults.vector_store),
        persist_dir=env.get("DOC_AGENT_PERSIST_DIR", defaults.persist_dir),
        max_upload_mb=int(env.get("DOC_AGENT_MAX_UPLOAD_MB", defaults.max_upload_mb)),
        max_table_rows=int(env.get("DOC_AGENT_MAX_TABLE_ROWS", defaults.max_table_rows)),
        max_table_cells=int(env.get("DOC_AGENT_MAX_TABLE_CELLS", defaults.max_table_cells)),
        include_hidden_sheets=include_hidden_sheets in {"true", "1", "yes", "on"},
        checkpoint_db=env.get("DOC_AGENT_CHECKPOINT_DB", defaults.checkpoint_db),
        chunk_size=int(env.get("DOC_AGENT_CHUNK_SIZE", defaults.chunk_size)),
        chunk_overlap=int(env.get("DOC_AGENT_CHUNK_OVERLAP", defaults.chunk_overlap)),
        retrieval_k=int(env.get("DOC_AGENT_RETRIEVAL_K", defaults.retrieval_k)),
        chat_timeout_s=float(env.get("DOC_AGENT_CHAT_TIMEOUT_S", defaults.chat_timeout_s)),
        summarize_timeout_s=summarize_timeout_s,
        llm_timeout_s=float(env.get("DOC_AGENT_LLM_TIMEOUT_S", defaults.llm_timeout_s)),
        llm_max_retries=int(env.get("DOC_AGENT_LLM_MAX_RETRIES", defaults.llm_max_retries)),
        summarize_workers=int(env.get("DOC_AGENT_SUMMARIZE_WORKERS", defaults.summarize_workers)),
        summarize_group_size=int(
            env.get("DOC_AGENT_SUMMARIZE_GROUP_SIZE", defaults.summarize_group_size)
        ),
        summarize_retry_pause_s=summarize_retry_pause_s,
        summarize_chunk_size=summarize_chunk_size,
        min_chunk_chars=min_chunk_chars,
        summarize_sample_ratio=summarize_sample_ratio,
        summarize_skip_references=skip_references in {"true", "1", "yes", "on"},
        rewrite_history_turns=int(
            env.get("DOC_AGENT_REWRITE_HISTORY_TURNS", defaults.rewrite_history_turns)
        ),
        ui_mode=env.get("DOC_AGENT_MODE", defaults.ui_mode),
        api_url=env.get("DOC_AGENT_API_URL", defaults.api_url),
        ui_timeout_s=ui_timeout_s,
    )
