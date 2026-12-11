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
from doc_agent.services.usage import (
    UsageTracker,
    UsageTrackingLLM,
    aggregate_usage,
    record_llm_usage,
)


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
        futures = [pool.submit(copy_context().run, llm.invoke, prompt) for prompt in prompts]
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


def _snapshot_of(llm, prompt="### TASK: qa\n---\nquestion", calls=1):
    tracker = UsageTracker()
    with tracker.activate():
        for _ in range(calls):
            UsageTrackingLLM(llm).invoke(prompt)
    return tracker.snapshot()


def _make(**fields):
    return type("Fake", (), fields)()


@pytest.mark.parametrize("thoughts", [None, 0, 9])
def test_gemini_thoughts_are_recorded_outside_output_tokens(thoughts):
    usage = _make(prompt_token_count=11, candidates_token_count=4, thoughts_token_count=thoughts)
    response = _make(text="answer", usage_metadata=usage)
    client = _make(models=_make(generate_content=lambda self, **kwargs: response))

    result = _snapshot_of(GeminiLLM(Settings(llm_model="gemini-test"), client=client))

    assert result["output_tokens"] == 4
    assert result["thinking_tokens"] == thoughts
    assert result["thinking_tokens_reported_calls"] == (thoughts is not None)


@pytest.mark.parametrize("details", [None, _make(thinking_tokens=6)])
def test_anthropic_thinking_is_recorded_without_changing_output_tokens(details):
    usage = _make(input_tokens=7, output_tokens=10, output_tokens_details=details)
    response = _make(content=[_make(type="text", text="answer")], usage=usage)
    client = _make(messages=_make(create=lambda self, **kwargs: response))

    result = _snapshot_of(AnthropicLLM(Settings(), client=client))

    assert result["output_tokens"] == 10
    assert result["thinking_tokens"] == (6 if details else None)
    assert result["thinking_tokens_reported_calls"] == (1 if details else 0)


def test_thinking_totals_count_only_reporting_calls():
    class SometimesThinking:
        def __init__(self, *counts):
            self.counts = list(counts)

        def invoke(self, prompt):
            record_llm_usage(5, 2, self.counts.pop(0))
            return "ok"

    partial = _snapshot_of(SometimesThinking(30, None), calls=2)
    silent = _snapshot_of(SometimesThinking(None))
    zero = _snapshot_of(SometimesThinking(0))
    assert partial["thinking_tokens"] == 30
    assert partial["per_node"]["qa"]["thinking_tokens"] == 30
    assert partial["per_node"]["qa"]["thinking_tokens_reported_calls"] == 1
    assert silent["thinking_tokens"] is None
    assert zero["thinking_tokens"] == 0

    old_format = {"llm_calls": 1, "per_node": {"qa": {"llm_calls": 1}}}
    total = aggregate_usage([partial, silent, zero, old_format])
    assert total["llm_calls"] == 5
    for values in (total, total["per_node"]["qa"]):
        assert values["thinking_tokens"] == 30
        assert values["thinking_tokens_reported_calls"] == 2
    unknown = aggregate_usage([silent, old_format])
    assert unknown["thinking_tokens"] is None
    assert unknown["thinking_tokens_reported_calls"] == 0


@pytest.mark.parametrize(
    ("provider", "thinking", "expected"),
    [
        ("gemini", 100, 0.00044),
        ("gemini", 0, 0.00004),
        ("gemini", None, None),
        ("anthropic", 3, 0.00004),
        ("anthropic", None, 0.00004),
        ("fake", 100, None),
    ],
)
def test_cost_with_thinking_is_additive(tmp_path, provider, thinking, expected):
    pricing_path = tmp_path / "pricing.json"
    price = {"input_usd_per_million": 2, "output_usd_per_million": 4}
    pricing_path.write_text(
        json.dumps([{"provider": provider, "model": "llm", **price}]), encoding="utf-8"
    )
    counts = {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}
    usage = {**counts, "thinking_tokens": thinking, "per_node": {"qa": counts}}

    result = attach_costs(usage, provider, "llm", pricing_path=pricing_path)

    assert result["llm_estimated_cost_usd"] == pytest.approx(0.00004)
    assert result["estimated_cost_usd"] == pytest.approx(0.00004)
    if expected is None:
        assert result["llm_estimated_cost_with_thinking_usd"] is None
    else:
        assert result["llm_estimated_cost_with_thinking_usd"] == pytest.approx(expected)
