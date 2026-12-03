import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from doc_agent.config import Settings
from doc_agent.services._gemini import make_gemini_client
from doc_agent.services.embeddings import FakeEmbedder, GeminiEmbedder
from doc_agent.services.errors import LLMError, call_with_retry
from doc_agent.services.llm import AnthropicLLM, FakeLLM, GeminiLLM
from doc_agent.services.pricing import attach_costs
from doc_agent.services.usage import UsageTracker, UsageTrackingLLM


def test_retried_failure_counts_as_call_and_retry_with_zero_tokens():
    class RetryOnceLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            def request():
                self.calls += 1
                if self.calls == 1:
                    raise LLMError("temporary", retryable=True)
                from doc_agent.services.usage import record_llm_usage

                record_llm_usage(5, 2)
                return "ok"

            return call_with_retry(
                request,
                max_retries=1,
                what="fake",
                sleep=lambda _: None,
                jitter=lambda: 0,
            )

    tracker = UsageTracker()
    llm = UsageTrackingLLM(RetryOnceLLM())
    with tracker.activate():
        assert llm.invoke("### TASK: qa\n---\nquestion") == "ok"

    usage = tracker.snapshot()
    assert usage["llm_calls"] == 2
    assert usage["retries"] == 1
    assert usage["input_tokens"] == 5
    assert usage["output_tokens"] == 2
    assert usage["usage_missing_calls"] == 0
    assert usage["per_node"]["qa"]["llm_calls"] == 2
    assert usage["per_node"]["qa"]["retries"] == 1


def test_successful_call_without_usage_makes_total_null_and_is_reported():
    class Silent:
        def invoke(self, prompt):
            from doc_agent.services.usage import record_llm_usage

            record_llm_usage(None, None)
            return "ok"

    tracker = UsageTracker()
    with tracker.activate():
        UsageTrackingLLM(Silent()).invoke("### TASK: summarize_chunk\n---\nx")
        UsageTrackingLLM(FakeLLM()).invoke("### TASK: summarize_chunk\n---\nx")

    node = tracker.snapshot()["per_node"]["summarize"]
    assert node["llm_calls"] == 2
    assert node["input_tokens"] is None
    assert node["output_tokens"] is None
    assert node["usage_missing_calls"] == 1


def test_worker_threads_with_retries_keep_summarize_tokens():
    class FlakyLLM:
        def __init__(self):
            self.lock = threading.Lock()
            self.seen = set()

        def invoke(self, prompt):
            from doc_agent.services.usage import record_llm_usage

            def request():
                with self.lock:
                    first = prompt not in self.seen
                    self.seen.add(prompt)
                if first:
                    raise LLMError("rate limit", retryable=True)
                record_llm_usage(3, 1)
                return "ok"

            return call_with_retry(
                request, max_retries=1, what="fake", sleep=lambda _: None, jitter=lambda: 0
            )

    tracker = UsageTracker()
    llm = UsageTrackingLLM(FlakyLLM())
    prompts = [f"### TASK: summarize_chunk\n---\nchunk {i}" for i in range(6)]
    with tracker.activate(), ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(copy_context().run, llm.invoke, p) for p in prompts]
        [future.result() for future in futures]

    node = tracker.snapshot()["per_node"]["summarize"]
    assert node["llm_calls"] == 12
    assert node["retries"] == 6
    assert node["input_tokens"] == 18
    assert node["output_tokens"] == 6
    assert node["usage_missing_calls"] == 0


def test_gemini_sdk_retries_are_disabled_for_tracked_retry_layer(monkeypatch):
    from google import genai

    captured = {}
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    monkeypatch.setattr(genai, "Client", lambda **kwargs: captured.update(kwargs))

    make_gemini_client(Settings(llm_timeout_s=12))

    assert captured["http_options"].retry_options.attempts == 1


def test_tracker_aggregates_node_usage_safely_across_workers():
    tracker = UsageTracker()
    llm = UsageTrackingLLM(FakeLLM())
    prompts = [
        "### TASK: qa\n---\nquestion",
        "### TASK: analysis\n---\nquestion",
    ] * 10
    with tracker.activate(), ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(copy_context().run, llm.invoke, prompt)
            for prompt in prompts
        ]
        [future.result() for future in futures]

    usage = tracker.snapshot()
    assert usage["llm_calls"] == 20
    assert usage["per_node"]["qa"]["llm_calls"] == 10
    assert usage["per_node"]["analysis"]["llm_calls"] == 10
    assert usage["input_tokens"] > 0
    assert usage["output_tokens"] > 0


def test_gemini_usage_uses_response_usage_metadata_fields():
    class Models:
        def generate_content(self, **kwargs):
            return type(
                "Response",
                (),
                {
                    "text": "answer",
                    "usage_metadata": type(
                        "Usage",
                        (),
                        {"prompt_token_count": 11, "candidates_token_count": 4},
                    )(),
                },
            )()

    class Client:
        models = Models()

    tracker = UsageTracker()
    with tracker.activate():
        UsageTrackingLLM(GeminiLLM(Settings(llm_model="gemini-test"), client=Client())).invoke(
            "### TASK: qa\n---\nquestion"
        )

    usage = tracker.snapshot()
    assert usage["input_tokens"] == 11
    assert usage["output_tokens"] == 4
    assert usage["per_node"]["qa"]["input_tokens"] == 11


def test_anthropic_usage_uses_messages_response_fields():
    block = type("Block", (), {"type": "text", "text": "answer"})()
    response = type(
        "Response",
        (),
        {
            "content": [block],
            "usage": type("Usage", (), {"input_tokens": 7, "output_tokens": 3})(),
        },
    )()
    client = type(
        "Client",
        (),
        {"messages": type("Messages", (), {"create": lambda self, **kwargs: response})()},
    )()
    tracker = UsageTracker()
    with tracker.activate():
        UsageTrackingLLM(AnthropicLLM(Settings(), client=client)).invoke(
            "### TASK: chat\n---\nhello"
        )

    usage = tracker.snapshot()
    assert usage["input_tokens"] == 7
    assert usage["output_tokens"] == 3
    assert usage["per_node"]["chat"]["llm_calls"] == 1


def test_embedding_calls_are_separate_and_provider_tokens_are_reported():
    class Models:
        def embed_content(self, **kwargs):
            return type(
                "Response",
                (),
                {
                    "embeddings": [type("Embedding", (), {"values": [0.1, 0.2]})()],
                    "usage_metadata": type("Usage", (), {"prompt_token_count": 9})(),
                },
            )()

    class Client:
        models = Models()

    tracker = UsageTracker()
    with tracker.activate():
        vectors = GeminiEmbedder(
            Settings(embedding_model="embedding-test"),
            client=Client(),
        ).embed(["input"])

    usage = tracker.snapshot()
    assert vectors == [[0.1, 0.2]]
    assert usage["llm_calls"] == 0
    assert usage["embedding_calls"] == 1
    assert usage["embedding_input_tokens"] == 9


def test_fake_embedding_calls_are_counted_without_claiming_token_usage():
    tracker = UsageTracker()
    with tracker.activate():
        FakeEmbedder().embed(["fake input"])

    usage = tracker.snapshot()
    assert usage["embedding_calls"] == 1
    assert usage["embedding_input_tokens"] is None


@pytest.mark.parametrize(
    ("model", "entry"),
    [
        ("test-model", []),
        (
            "tbd-model",
            [
                {
                    "provider": "fake",
                    "model": "tbd-model",
                    "input_usd_per_million": None,
                    "output_usd_per_million": None,
                }
            ],
        ),
    ],
)
def test_missing_or_tbd_pricing_returns_null_and_warns(tmp_path, caplog, model, entry):
    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(json.dumps(entry), encoding="utf-8")
    usage = {
        "llm_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "per_node": {
            "qa": {
                "llm_calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
            }
        },
    }

    result = attach_costs(usage, "fake", model, pricing_path=pricing_path)

    assert result["estimated_cost_usd"] is None
    assert result["per_node"]["qa"]["estimated_cost_usd"] is None
    assert "estimated_cost_usd is null" in caplog.text


def test_missing_pricing_file_is_nonfatal_and_warns(tmp_path, caplog):
    result = attach_costs(
        {
            "llm_calls": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "per_node": {},
        },
        "fake",
        "missing",
        pricing_path=tmp_path / "not-created.json",
    )

    assert result["estimated_cost_usd"] is None
    assert "estimated_cost_usd is null" in caplog.text


def test_run_cost_includes_priced_llm_and_embedding_usage(tmp_path):
    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            [
                {
                    "provider": "fake",
                    "model": "llm",
                    "input_usd_per_million": 2,
                    "output_usd_per_million": 4,
                },
                {
                    "provider": "fake",
                    "model": "embedder",
                    "input_usd_per_million": 3,
                    "output_usd_per_million": None,
                },
            ]
        ),
        encoding="utf-8",
    )

    result = attach_costs(
        {
            "llm_calls": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "embedding_calls": 1,
            "embedding_input_tokens": 9,
            "per_node": {
                "qa": {
                    "llm_calls": 1,
                    "input_tokens": 10,
                    "output_tokens": 5,
                }
            },
        },
        "fake",
        "llm",
        embedding_provider="fake",
        embedding_model="embedder",
        pricing_path=pricing_path,
    )

    assert result["per_node"]["qa"]["estimated_cost_usd"] == pytest.approx(0.00004)
    assert result["embedding_estimated_cost_usd"] == pytest.approx(0.000027)
    assert result["estimated_cost_usd"] == pytest.approx(0.000067)


def test_llm_cost_is_reported_when_embedding_tokens_are_unreported(tmp_path):
    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            [
                {
                    "provider": "fake",
                    "model": "llm",
                    "input_usd_per_million": 2,
                    "output_usd_per_million": 4,
                },
                {
                    "provider": "fake",
                    "model": "embedder",
                    "input_usd_per_million": 3,
                    "output_usd_per_million": None,
                },
            ]
        ),
        encoding="utf-8",
    )

    result = attach_costs(
        {
            "llm_calls": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "embedding_calls": 1,
            "embedding_input_tokens": None,
            "per_node": {"qa": {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}},
        },
        "fake",
        "llm",
        embedding_provider="fake",
        embedding_model="embedder",
        pricing_path=pricing_path,
    )

    assert result["estimated_cost_usd"] is None
    assert result["llm_estimated_cost_usd"] == pytest.approx(0.00004)