import pytest

from doc_agent.config import Settings, load_settings

ENV_VARS = [
    "DOC_AGENT_LLM_PROVIDER",
    "DOC_AGENT_LLM_MODEL",
    "DOC_AGENT_ANTHROPIC_MODEL",
    "DOC_AGENT_EMBEDDING_PROVIDER",
    "DOC_AGENT_EMBEDDING_MODEL",
    "DOC_AGENT_VECTOR_STORE",
    "DOC_AGENT_PERSIST_DIR",
    "DOC_AGENT_CHUNK_SIZE",
    "DOC_AGENT_CHUNK_OVERLAP",
    "DOC_AGENT_RETRIEVAL_K",
    "DOC_AGENT_MAX_UPLOAD_MB",
    "DOC_AGENT_MAX_TABLE_ROWS",
    "DOC_AGENT_MAX_TABLE_CELLS",
    "DOC_AGENT_INCLUDE_HIDDEN_SHEETS",
    "DOC_AGENT_CHAT_TIMEOUT_S",
    "DOC_AGENT_SUMMARIZE_TIMEOUT_S",
    "DOC_AGENT_LLM_TIMEOUT_S",
    "DOC_AGENT_LLM_MAX_RETRIES",
    "DOC_AGENT_CHECKPOINT_DB",
    "DOC_AGENT_SUMMARIZE_WORKERS",
    "DOC_AGENT_SUMMARIZE_GROUP_SIZE",
    "DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S",
    "DOC_AGENT_SUMMARIZE_CHUNK_SIZE",
    "DOC_AGENT_MIN_CHUNK_CHARS",
    "DOC_AGENT_SUMMARIZE_SAMPLE_RATIO",
    "DOC_AGENT_SUMMARIZE_SKIP_REFERENCES",
    "DOC_AGENT_REWRITE_HISTORY_TURNS",
    "DOC_AGENT_MODE",
    "DOC_AGENT_API_URL",
    "DOC_AGENT_UI_TIMEOUT_S",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        # setenv first so teardown removes anything load_dotenv() adds during the test
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def test_defaults():
    settings = load_settings()
    assert settings == Settings()
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "fake"
    assert settings.llm_model == ""
    assert settings.anthropic_model == "claude-haiku-5-5"
    assert settings.embedding_provider == "fake"
    assert settings.embedding_model == ""
    assert settings.vector_store == "memory"
    assert settings.checkpoint_db == ""
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50
    assert settings.retrieval_k == 4
    assert settings.summarize_skip_references is True
    assert settings.persist_dir == ".doc_agent_data"
    assert settings.max_upload_mb == 20
    assert settings.max_table_rows == 20_000
    assert settings.max_table_cells == 200_000
    assert not settings.include_hidden_sheets
    assert settings.chat_timeout_s == 120.0
    assert settings.summarize_timeout_s == 600.0
    assert settings.llm_timeout_s == 60.0
    assert settings.llm_max_retries == 8
    assert settings.summarize_workers == 2
    assert settings.summarize_group_size == 16
    assert settings.summarize_retry_pause_s == 20
    assert settings.summarize_chunk_size is None
    assert settings.min_chunk_chars == 0
    assert settings.summarize_sample_ratio == 1.0
    assert settings.rewrite_history_turns == 4
    assert settings.ui_mode == "embedded"
    assert settings.api_url == "http://127.0.0.1:8000"
    assert settings.ui_timeout_s == 660.0


def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("DOC_AGENT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("DOC_AGENT_LLM_MODEL", "some-model")
    monkeypatch.setenv("DOC_AGENT_ANTHROPIC_MODEL", "claude-test")
    monkeypatch.setenv("DOC_AGENT_EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("DOC_AGENT_EMBEDDING_MODEL", "some-embedding")
    monkeypatch.setenv("DOC_AGENT_PERSIST_DIR", "store")
    monkeypatch.setenv("DOC_AGENT_MAX_UPLOAD_MB", "7")
    monkeypatch.setenv("DOC_AGENT_MAX_TABLE_ROWS", "900")
    monkeypatch.setenv("DOC_AGENT_MAX_TABLE_CELLS", "12000")
    monkeypatch.setenv("DOC_AGENT_INCLUDE_HIDDEN_SHEETS", "yes")
    monkeypatch.setenv("DOC_AGENT_CHAT_TIMEOUT_S", "12.5")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_TIMEOUT_S", "45")
    monkeypatch.setenv("DOC_AGENT_LLM_TIMEOUT_S", "12.5")
    monkeypatch.setenv("DOC_AGENT_LLM_MAX_RETRIES", "5")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_WORKERS", "6")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_GROUP_SIZE", "4")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S", "2.5")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_CHUNK_SIZE", "250")
    monkeypatch.setenv("DOC_AGENT_MIN_CHUNK_CHARS", "80")
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_SAMPLE_RATIO", "0.5")
    monkeypatch.setenv("DOC_AGENT_REWRITE_HISTORY_TURNS", "0")
    monkeypatch.setenv("DOC_AGENT_MODE", "embedded")
    monkeypatch.setenv("DOC_AGENT_API_URL", "http://localhost:9000")
    monkeypatch.setenv("DOC_AGENT_UI_TIMEOUT_S", "90")
    settings = load_settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "some-model"
    assert settings.anthropic_model == "claude-test"
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_model == "some-embedding"
    assert settings.persist_dir == "store"
    assert settings.max_upload_mb == 7
    assert settings.max_table_rows == 900
    assert settings.max_table_cells == 12000
    assert settings.include_hidden_sheets
    assert settings.chat_timeout_s == 12.5
    assert settings.summarize_timeout_s == 45.0
    assert settings.llm_timeout_s == 12.5
    assert settings.llm_max_retries == 5
    assert settings.summarize_workers == 6
    assert settings.summarize_group_size == 4
    assert settings.summarize_retry_pause_s == 2.5
    assert settings.summarize_chunk_size == 250
    assert settings.min_chunk_chars == 80
    assert settings.summarize_sample_ratio == 0.5
    assert settings.rewrite_history_turns == 0
    assert settings.ui_mode == "embedded"
    assert settings.api_url == "http://localhost:9000"
    assert settings.ui_timeout_s == 90.0


def test_ui_timeout_default_exceeds_custom_summarize_timeout(monkeypatch):
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_TIMEOUT_S", "900")
    assert load_settings().ui_timeout_s == 960.0


def test_dotenv_file_is_picked_up(tmp_path):
    (tmp_path / ".env").write_text("DOC_AGENT_LLM_MODEL=from-dotenv\n", encoding="utf-8")
    assert load_settings().llm_model == "from-dotenv"


def test_summarize_skip_references_setting_parses_and_rejects_invalid(monkeypatch):
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", "true")
    assert load_settings().summarize_skip_references is True
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", "0")
    assert load_settings().summarize_skip_references is False
    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", "maybe")
    with pytest.raises(ValueError, match="DOC_AGENT_SUMMARIZE_SKIP_REFERENCES"):
        load_settings()


def test_hidden_sheet_setting_rejects_invalid_boolean(monkeypatch):
    monkeypatch.setenv("DOC_AGENT_INCLUDE_HIDDEN_SHEETS", "sometimes")

    with pytest.raises(ValueError, match="must be a boolean"):
        load_settings()


@pytest.mark.parametrize(
    ("name", "attribute"),
    [
        ("DOC_AGENT_INCLUDE_HIDDEN_SHEETS", "include_hidden_sheets"),
        ("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", "summarize_skip_references"),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" TRUE ", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        (" FALSE ", False),
        ("0", False),
        ("no", False),
        ("off", False),
    ],
)
def test_boolean_settings_accept_supported_values(monkeypatch, name, attribute, value, expected):
    monkeypatch.setenv(name, value)
    assert getattr(load_settings(), attribute) is expected


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("DOC_AGENT_SUMMARIZE_CHUNK_SIZE", "0", "must be positive"),
        ("DOC_AGENT_MIN_CHUNK_CHARS", "-1", "must not be negative"),
        ("DOC_AGENT_SUMMARIZE_SAMPLE_RATIO", "1.1", "at most 1"),
        ("DOC_AGENT_SUMMARIZE_SAMPLE_RATIO", "0", "greater than 0"),
        ("DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S", "-1", "not negative"),
        ("DOC_AGENT_SUMMARIZE_RETRY_PAUSE_S", "nan", "finite"),
    ],
)
def test_summarization_settings_reject_invalid_values(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        load_settings()


def test_real_environment_wins_over_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DOC_AGENT_LLM_MODEL=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("DOC_AGENT_LLM_MODEL", "from-env")
    assert load_settings().llm_model == "from-env"


def test_repr_contains_no_secrets(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    assert "super-secret-value" not in repr(load_settings())
    assert "key" not in repr(Settings()).lower()
