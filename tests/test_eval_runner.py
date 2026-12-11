import json
import os
import threading

import pytest

from doc_agent.config import Settings
from doc_agent.eval.runner import main, run_evaluation
from doc_agent.services import Services
from doc_agent.services.errors import LLMError, ProviderAccessError
from doc_agent.services.llm import LLM_PROVIDERS, AnthropicLLM, FakeLLM
from doc_agent.services.vectorstore import InMemoryVectorStore


def _write_dataset(path):
    rows = [
        {
            "id": "qa-1",
            "question": "What are Scrum sprints?",
            "reference_answer": "Scrum organizes work into sprints.",
            "source_docs": ["notes.txt"],
            "expected_intent": "qa",
        },
        {
            "id": "analysis-1",
            "question": "Compare Scrum and Kanban.",
            "reference_answer": "The excerpt mentions both methods.",
            "source_docs": ["notes.txt"],
            "expected_intent": "analysis",
        },
        {
            "id": "summary-1",
            "question": "Summarize the document.",
            "reference_answer": "The document discusses Scrum and Kanban.",
            "source_docs": ["notes.txt"],
            "expected_intent": "summarize",
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _make_offline_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in [name for name in os.environ if name.startswith("DOC_AGENT_")]:
        monkeypatch.delenv(name)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.txt").write_text(
        "Scrum organizes work into sprints. Kanban organizes work into a flow.",
        encoding="utf-8",
    )
    dataset = tmp_path / "dataset.jsonl"
    _write_dataset(dataset)
    return dataset, docs


def test_runner_writes_offline_metrics_and_null_judge_scores(tmp_path, monkeypatch, capsys):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    output_path = tmp_path / "results" / "baseline.json"

    assert (
        main(
            [
                "--dataset",
                str(dataset),
                "--docs",
                str(docs),
                "--limit",
                "3",
                "--k",
                "2",
                "--chunk-size",
                "80",
                "--chunk-overlap",
                "10",
                "--out",
                str(output_path),
            ]
        )
        == 0
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["counts"] == {
        "dataset_rows": 3,
        "run": 2,
        "skipped": 1,
        "skipped_chunks": 0,
        "llm_calls_expected": 4,
        "llm_calls_actual": 4,
        "unavailable_answers": 0,
    }
    assert output["usage"]["llm_calls"] == 4
    assert output["usage"]["per_node"]["router"]["llm_calls"] == 2
    assert output["usage"]["per_node"]["qa"]["llm_calls"] == 1
    assert output["usage"]["input_tokens"] > 0
    assert output["usage"]["output_tokens"] > 0
    assert output["usage"]["estimated_cost_usd"] is None
    assert output["results"][0]["usage"]["llm_calls"] == 2
    assert output["results"][0]["usage"]["per_node"]["qa"]["llm_calls"] == 1
    settings = output["settings"]
    for key in ("commit", "uncommitted_changes"):
        settings.pop(key)
    assert len(settings.pop("dataset_sha256")) == 64
    assert list(settings.pop("docs_sha256")) == ["notes.txt"]
    assert settings == {
        "chunk_size": 80,
        "summarize_chunk_size": 80,
        "chunk_overlap": 10,
        "summarize_group_size": 16,
        "summarize_workers": 2,
        "summarize_retry_pause_s": 20.0,
        "min_chunk_chars": 0,
        "summarize_sample_ratio": 1.0,
        "summarize_skip_references": True,
        "k": 2,
        "provider": "fake",
        "model": "",
        "max_output_tokens": None,
        "embedding_provider": "fake",
        "embedding_model": "",
        "vector_store": "memory",
        "other_indexed_documents": 0,
        "dataset": dataset.as_posix(),
        "docs": str(docs),
    }
    assert output["metrics"]["intent_accuracy"] == 1
    assert output["metrics"]["retrieval_hit_rate"] == 1
    assert output["metrics"]["invalid_citation_rate"] == 0
    assert output["metrics"]["key_fact_answer_rate"] is None
    assert output["metrics"]["key_fact_context_rate"] is None
    assert isinstance(output["metrics"]["avg_latency_ms"]["per_question"], float)
    assert output["metrics"]["avg_latency_ms"]["per_node"]
    assert output["metrics"]["faithfulness"] is None
    assert output["metrics"]["answer_relevance"] is None
    assert output["metrics"]["context_relevance"] is None
    assert output["judge"]["status"] == "disabled"
    console = capsys.readouterr().out
    assert "Expected LLM calls: 4" in console
    assert "Actual LLM calls: 4" in console
    assert "Judge metrics: null" in console


def test_runner_can_include_summarize_questions_offline(tmp_path, monkeypatch):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    output_path = tmp_path / "results" / "with-summarize.json"

    main(
        [
            "--dataset",
            str(dataset),
            "--docs",
            str(docs),
            "--include-summarize",
            "--out",
            str(output_path),
        ]
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["counts"]["run"] == 3
    assert output["counts"]["skipped"] == 0
    assert output["counts"]["llm_calls_expected"] == 6
    assert output["counts"]["llm_calls_actual"] == 6
    assert output["usage"]["per_node"]["summarize"]["llm_calls"] == 1
    assert output["metrics"]["retrieval_hit_rate"] == 1


def test_runner_records_and_aggregates_summary_outcomes(tmp_path, monkeypatch):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    summary_row = rows[-1]
    dataset.write_text(json.dumps(summary_row) + "\n", encoding="utf-8")
    (docs / "notes.txt").write_text("AAAAAAAAAABBBBBBBBBBCCCCCCCCCC", encoding="utf-8")

    class PartialLLM(FakeLLM):
        def __init__(self):
            self.lock = threading.Lock()
            self.c_calls = 0

        def invoke(self, prompt):
            if "### TASK: summarize_chunk" in prompt:
                if prompt.endswith("BBBBBBBBBB"):
                    raise LLMError("unavailable")
                if prompt.endswith("CCCCCCCCCC"):
                    with self.lock:
                        self.c_calls += 1
                        if self.c_calls == 1:
                            raise LLMError("unavailable")
            if "### TASK: summarize_reduce" in prompt:
                raise LLMError("unavailable")
            return super().invoke(prompt)

    output = run_evaluation(
        dataset,
        docs,
        Settings(chunk_size=10, chunk_overlap=0, summarize_retry_pause_s=0),
        out_path=tmp_path / "output.json",
        include_summarize=True,
        services=Services(llm=PartialLLM(), store=InMemoryVectorStore()),
    )
    row = output["results"][0]
    for key in ("failed_chunks", "recovered_chunks", "failed_merges"):
        assert row[key] == row["usage"][key] == output["usage"][key] == 1
    assert "Note: 1 of 3 parts" in row["answer"]


def test_runner_group_size_and_sample_ratio_change_fake_call_counts(tmp_path, monkeypatch):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    summary_row = next(row for row in rows if row["expected_intent"] == "summarize")
    dataset.write_text(json.dumps(summary_row) + "\n", encoding="utf-8")

    def run(name, *overrides):
        output_path = tmp_path / f"{name}.json"
        main(
            [
                "--dataset",
                str(dataset),
                "--docs",
                str(docs),
                "--include-summarize",
                "--limit",
                "1",
                "--summarize-chunk-size",
                "20",
                "--chunk-overlap",
                "5",
                "--out",
                str(output_path),
                *overrides,
            ]
        )
        return json.loads(output_path.read_text(encoding="utf-8"))

    group_two = run("group-two", "--summarize-group-size", "2")
    group_eight = run("group-eight", "--summarize-group-size", "8")
    half_sample = run("half-sample", "--summarize-sample-ratio", "0.5")
    large_chunks = run("large-chunks", "--summarize-chunk-size", "40")

    assert group_two["counts"]["llm_calls_actual"] == 10
    assert group_two["counts"]["llm_calls_expected"] == 10
    assert group_eight["counts"]["llm_calls_actual"] == 7
    assert half_sample["counts"]["llm_calls_actual"] == 5
    assert large_chunks["counts"]["llm_calls_actual"] == 4
    assert large_chunks["counts"]["llm_calls_actual"] < group_eight["counts"]["llm_calls_actual"]
    assert group_eight["settings"]["summarize_chunk_size"] == 20
    assert half_sample["settings"]["summarize_sample_ratio"] == 0.5


def test_runner_skip_references_flag_drops_back_matter_and_reports_count(tmp_path, monkeypatch):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    summary_row = next(row for row in rows if row["expected_intent"] == "summarize")
    dataset.write_text(json.dumps(summary_row) + "\n", encoding="utf-8")
    body = "".join(f"Body paragraph {i} about beams and plasma physics results. " for i in range(8))
    entries = "".join(
        f"[{i}] A. Author, Journal {i}, doi:10.1000/abc{i} https://example.org/{i}\n"
        for i in range(1, 30)
    )
    (docs / "notes.txt").write_text(f"{body}\nReferences\n{entries}", encoding="utf-8")

    def run(name, *flags):
        out = tmp_path / f"{name}.json"
        main(
            [
                "--dataset",
                str(dataset),
                "--docs",
                str(docs),
                "--include-summarize",
                "--summarize-chunk-size",
                "200",
                "--chunk-overlap",
                "20",
                "--out",
                str(out),
                *flags,
            ]
        )
        return json.loads(out.read_text(encoding="utf-8"))

    monkeypatch.setenv("DOC_AGENT_SUMMARIZE_SKIP_REFERENCES", "false")
    full = run("full")
    trimmed = run("trimmed", "--summarize-skip-references")

    assert full["counts"]["skipped_chunks"] == 0
    assert full["settings"]["summarize_skip_references"] is False
    skipped = trimmed["counts"]["skipped_chunks"]
    assert skipped > 0
    assert trimmed["usage"]["skipped_chunks"] == skipped
    assert trimmed["settings"]["summarize_skip_references"] is True
    assert trimmed["counts"]["llm_calls_actual"] < full["counts"]["llm_calls_actual"]
    assert trimmed["counts"]["llm_calls_actual"] == trimmed["counts"]["llm_calls_expected"]


def test_judge_flag_keeps_scores_null_when_only_fake_provider_is_configured(
    tmp_path, monkeypatch, capsys
):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    output_path = tmp_path / "results" / "judge.json"

    main(
        [
            "--dataset",
            str(dataset),
            "--docs",
            str(docs),
            "--limit",
            "1",
            "--judge",
            "--out",
            str(output_path),
        ]
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["metrics"]["faithfulness"] is None
    assert output["metrics"]["answer_relevance"] is None
    assert output["metrics"]["context_relevance"] is None
    assert output["judge"]["status"] == "unavailable"
    assert "DOC_AGENT_LLM_PROVIDER=gemini" in output["judge"]["reason"]
    assert "Judge metrics: null" in capsys.readouterr().out


def test_runner_lists_missing_key_facts_for_each_question(tmp_path, monkeypatch):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    rows[0]["key_facts"] = ["Scrum", "missing fact"]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output_path = tmp_path / "results" / "key-facts.json"

    main(
        [
            "--dataset",
            str(dataset),
            "--docs",
            str(docs),
            "--limit",
            "1",
            "--out",
            str(output_path),
        ]
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))
    result = output["results"][0]
    assert result["key_facts"] == ["Scrum", "missing fact"]
    assert result["missing_key_facts"] == {
        "answer": ["missing fact"],
        "context": ["missing fact"],
    }
    assert output["metrics"]["key_fact_answer_rate"] == 0.5
    assert output["metrics"]["key_fact_context_rate"] == 0.5


def test_skipped_chunks_is_zero_when_no_summarize_question_runs(tmp_path, monkeypatch, capsys):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    body = "".join(f"Body paragraph {i} about beams and plasma physics results. " for i in range(8))
    entries = "".join(
        f"[{i}] A. Author, Journal {i}, doi:10.1000/abc{i} https://example.org/{i}\n"
        for i in range(1, 30)
    )
    (docs / "notes.txt").write_text(f"{body}\nReferences\n{entries}", encoding="utf-8")
    out = tmp_path / "qa-only.json"

    main(
        [
            "--dataset",
            str(dataset),
            "--docs",
            str(docs),
            "--summarize-chunk-size",
            "200",
            "--chunk-overlap",
            "20",
            "--summarize-skip-references",
            "--out",
            str(out),
        ]
    )

    output = json.loads(out.read_text(encoding="utf-8"))
    assert output["counts"]["skipped_chunks"] == 0
    assert output["usage"]["skipped_chunks"] == 0
    assert "Skipped back-matter chunks" not in capsys.readouterr().out


class FailingLLM(FakeLLM):
    """Raise `error` on the given 1-based call numbers."""

    def __init__(self, error, *failing_calls):
        self.error = error
        self.failing_calls = failing_calls
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.calls in self.failing_calls:
            raise self.error
        return super().invoke(prompt)


def _run_with(llm, dataset, docs, out, monkeypatch):
    monkeypatch.setitem(LLM_PROVIDERS, "fake", lambda settings: llm)
    return main(["--dataset", str(dataset), "--docs", str(docs), "--out", str(out)])


def test_rejected_first_call_aborts_the_run(tmp_path, monkeypatch, capsys):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out.json"
    llm = FailingLLM(ProviderAccessError("Anthropic authentication failed."), 1)

    assert _run_with(llm, dataset, docs, out, monkeypatch) == 1

    assert llm.calls == 1
    assert not out.exists()
    errors = capsys.readouterr().err
    assert "Evaluation aborted" in errors
    assert "Anthropic authentication failed." in errors


@pytest.mark.parametrize("status", [400, 404])
def test_unknown_model_on_the_first_call_aborts_the_run(tmp_path, monkeypatch, capsys, status):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out.json"

    class Messages:
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            error = Exception("model: no-such-model")
            error.status_code = status
            raise error

    client = type("Client", (), {"messages": Messages()})()
    llm = AnthropicLLM(Settings(anthropic_model="no-such-model"), client=client)

    assert _run_with(llm, dataset, docs, out, monkeypatch) == 1

    assert client.messages.calls == 1
    assert not out.exists()
    assert "no-such-model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "failing_call"),
    [(LLMError("temporary", retryable=True), 1), (ProviderAccessError("no credit"), 2)],
)
def test_transient_or_later_errors_do_not_abort_the_run(
    tmp_path, monkeypatch, capsys, error, failing_call
):
    dataset, docs = _make_offline_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out.json"
    llm = FailingLLM(error, failing_call)

    assert _run_with(llm, dataset, docs, out, monkeypatch) == 0

    assert len(json.loads(out.read_text(encoding="utf-8"))["results"]) == 2
    if failing_call == 2:
        assert "1 of 2 answers failed" in capsys.readouterr().out
