import math
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MAX_UPLOAD_MB = 20
DEFAULT_MAX_TABLE_ROWS = 20_000
DEFAULT_MAX_TABLE_CELLS = 200_000
DEFAULT_DEMO_BANNER = (
    "Please don't enter private information. Questions are sent to the Anthropic API; "
    "uploaded documents are also sent to the Gemini API for embeddings (free tier)."
)
# The default when visitors may choose the model.
DEMO_BANNER_MODEL_SWITCH = (
    "Please don't enter private information. Questions are sent to the Anthropic or Gemini API, "
    "depending on the model you choose; uploaded documents are also sent to the Gemini API for "
    "embeddings."
)


def _source_key(source: str) -> str:
    return unicodedata.normalize("NFC", source).strip().casefold()


@dataclass(frozen=True)
class Settings:
    """Validated application settings loaded from environment variables and `.env`."""

    log_level: str = "INFO"
    llm_provider: str = "fake"
    llm_model: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    # Used for Gemini only when Claude is the default and `llm_model` is taken by its name.
    gemini_model: str = "gemini-3.5-flash-lite"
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
    # Read-only public demo; the limits below apply only when it is on.
    demo_mode: bool = False
    max_requests_per_session: int = 30
    max_requests_per_day: int = 300
    max_summaries_per_day: int = 5
    max_concurrent_requests: int = 2
    max_question_chars: int = 1000
    # Uploads in the demo; ignored without a password (see `demo_uploads_enabled`).
    demo_allow_uploads: bool = False
    demo_max_upload_mb: int = 5
    demo_max_uploaded_documents: int = 5
    # Choice of model in the demo; ignored without a password (see `demo_model_switch_enabled`).
    demo_allow_model_switch: bool = False
    # Time allowed for one demo upload, instead of the shorter limit for questions.
    demo_upload_timeout_seconds: float = 240.0
    # Pre-loaded documents, which visitors can never replace or delete. Setting the variable to an
    # empty value protects nothing; leaving it out keeps this default.
    demo_seed_documents: tuple[str, ...] = ("2611.13436v1.pdf",)
    # The notice shown to every demo visitor.
    demo_banner_text: str = DEFAULT_DEMO_BANNER
    # Optional UI password; empty leaves the UI open. Hidden from repr.
    app_password: str = field(default="", repr=False)

    @property
    def checkpoint_path(self) -> Path:
        """Resolve the configured SQLite checkpoint path."""
        if self.checkpoint_db:
            return Path(self.checkpoint_db)
        return Path(self.persist_dir) / "checkpoints.sqlite"

    @property
    def demo_uploads_enabled(self) -> bool:
        """Whether demo visitors who entered the password may upload; never without a password."""
        return self.demo_mode and self.demo_allow_uploads and bool(self.app_password)

    @property
    def demo_uploads_need_password(self) -> bool:
        """Whether demo uploads were requested but are ignored because no password is set."""
        return self.demo_mode and self.demo_allow_uploads and not self.app_password

    @property
    def demo_model_switch_enabled(self) -> bool:
        """Whether demo visitors who entered the password may choose the model."""
        return self.demo_mode and self.demo_allow_model_switch and bool(self.app_password)

    @property
    def demo_model_switch_needs_password(self) -> bool:
        """Whether the model choice was requested but is ignored because no password is set."""
        return self.demo_mode and self.demo_allow_model_switch and not self.app_password

    @property
    def demo_notice(self) -> str:
        """The notice in force: the configured text, or the default for the available models."""
        if self.demo_model_switch_enabled and self.demo_banner_text == DEFAULT_DEMO_BANNER:
            return DEMO_BANNER_MODEL_SWITCH
        return self.demo_banner_text

    def chat_model(self, provider: str) -> str:
        """Return the model name configured for a chat provider."""
        if provider == "anthropic":
            return self.anthropic_model
        # DOC_AGENT_LLM_MODEL may hold Claude's name, which must never be sent to Gemini.
        if provider == "gemini" and self.llm_provider == "anthropic":
            if not self.llm_model or self.llm_model.startswith("claude"):
                return self.gemini_model
        return self.llm_model

    @property
    def upload_limit_mb(self) -> int:
        """The upload size limit in force, which is the stricter of the two in demo mode."""
        if self.demo_mode:
            return min(self.max_upload_mb, self.demo_max_upload_mb)
        return self.max_upload_mb

    def is_seed_document(self, source: str) -> bool:
        """Whether a source is one of the demo's pre-loaded documents, ignoring letter case."""
        return _source_key(source) in {_source_key(name) for name in self.demo_seed_documents}


def _parse_boolean(name: str, value: str) -> bool:
    value = value.strip().lower()
    if value not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        raise ValueError(f"{name} must be a boolean")
    return value in {"true", "1", "yes", "on"}


def _parse_limit(name: str, default: int, minimum: int) -> int:
    value = int(os.environ.get(name, "").strip() or default)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _parse_names(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Read a list of names; an absent variable means the default, an empty one means no names."""
    value = os.environ.get(name)
    if value is None:
        return default
    # Semicolons, because file names often contain commas.
    return tuple(part.strip() for part in value.split(";") if part.strip())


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
    include_hidden_sheets = _parse_boolean(
        "DOC_AGENT_INCLUDE_HIDDEN_SHEETS", env.get("DOC_AGENT_INCLUDE_HIDDEN_SHEETS", "false")
    )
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
    demo_upload_timeout_seconds = float(
        env.get("DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS", "").strip()
        or defaults.demo_upload_timeout_seconds
    )
    if not math.isfinite(demo_upload_timeout_seconds) or demo_upload_timeout_seconds <= 0:
        raise ValueError("DOC_AGENT_DEMO_UPLOAD_TIMEOUT_SECONDS must be finite and positive")
    skip_references = _parse_boolean(
        "DOC_AGENT_SUMMARIZE_SKIP_REFERENCES",
        env.get("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", str(defaults.summarize_skip_references)),
    )
    llm_provider = env.get("DOC_AGENT_LLM_PROVIDER", defaults.llm_provider)
    llm_model = env.get("DOC_AGENT_LLM_MODEL", defaults.llm_model)
    # DOC_AGENT_LLM_MODEL also names the Claude model, unless it still holds another provider's.
    claude_in_llm_model = llm_provider == "anthropic" and llm_model.startswith("claude")
    default_claude = llm_model if claude_in_llm_model else defaults.anthropic_model
    return Settings(
        log_level=env.get("DOC_AGENT_LOG_LEVEL", defaults.log_level),
        llm_provider=llm_provider,
        llm_model=llm_model,
        anthropic_model=env.get("DOC_AGENT_ANTHROPIC_MODEL", default_claude),
        gemini_model=env.get("DOC_AGENT_GEMINI_MODEL", "").strip() or defaults.gemini_model,
        embedding_provider=env.get("DOC_AGENT_EMBEDDING_PROVIDER", defaults.embedding_provider),
        embedding_model=env.get("DOC_AGENT_EMBEDDING_MODEL", defaults.embedding_model),
        vector_store=env.get("DOC_AGENT_VECTOR_STORE", defaults.vector_store),
        persist_dir=env.get("DOC_AGENT_PERSIST_DIR", defaults.persist_dir),
        max_upload_mb=int(env.get("DOC_AGENT_MAX_UPLOAD_MB", defaults.max_upload_mb)),
        max_table_rows=int(env.get("DOC_AGENT_MAX_TABLE_ROWS", defaults.max_table_rows)),
        max_table_cells=int(env.get("DOC_AGENT_MAX_TABLE_CELLS", defaults.max_table_cells)),
        include_hidden_sheets=include_hidden_sheets,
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
        summarize_skip_references=skip_references,
        rewrite_history_turns=int(
            env.get("DOC_AGENT_REWRITE_HISTORY_TURNS", defaults.rewrite_history_turns)
        ),
        ui_mode=env.get("DOC_AGENT_MODE", defaults.ui_mode),
        api_url=env.get("DOC_AGENT_API_URL", defaults.api_url),
        ui_timeout_s=ui_timeout_s,
        demo_mode=_parse_boolean(
            "DOC_AGENT_DEMO_MODE", env.get("DOC_AGENT_DEMO_MODE", "").strip() or "false"
        ),
        max_requests_per_session=_parse_limit(
            "DOC_AGENT_MAX_REQUESTS_PER_SESSION", defaults.max_requests_per_session, 0
        ),
        max_requests_per_day=_parse_limit(
            "DOC_AGENT_MAX_REQUESTS_PER_DAY", defaults.max_requests_per_day, 0
        ),
        max_summaries_per_day=_parse_limit(
            "DOC_AGENT_MAX_SUMMARIES_PER_DAY", defaults.max_summaries_per_day, 0
        ),
        max_concurrent_requests=_parse_limit(
            "DOC_AGENT_MAX_CONCURRENT_REQUESTS", defaults.max_concurrent_requests, 1
        ),
        max_question_chars=_parse_limit(
            "DOC_AGENT_MAX_QUESTION_CHARS", defaults.max_question_chars, 1
        ),
        demo_allow_uploads=_parse_boolean(
            "DOC_AGENT_DEMO_ALLOW_UPLOADS",
            env.get("DOC_AGENT_DEMO_ALLOW_UPLOADS", "").strip() or "false",
        ),
        demo_max_upload_mb=_parse_limit(
            "DOC_AGENT_DEMO_MAX_UPLOAD_MB", defaults.demo_max_upload_mb, 1
        ),
        demo_max_uploaded_documents=_parse_limit(
            "DOC_AGENT_DEMO_MAX_UPLOADED_DOCUMENTS", defaults.demo_max_uploaded_documents, 0
        ),
        demo_allow_model_switch=_parse_boolean(
            "DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH",
            env.get("DOC_AGENT_DEMO_ALLOW_MODEL_SWITCH", "").strip() or "false",
        ),
        demo_upload_timeout_seconds=demo_upload_timeout_seconds,
        demo_seed_documents=_parse_names(
            "DOC_AGENT_DEMO_SEED_DOCUMENTS", defaults.demo_seed_documents
        ),
        # An empty value keeps the default, so the notice cannot be switched off by accident.
        demo_banner_text=" ".join(env.get("DOC_AGENT_DEMO_BANNER_TEXT", "").split())
        or defaults.demo_banner_text,
        app_password=env.get("DOC_AGENT_APP_PASSWORD", defaults.app_password).strip(),
    )
