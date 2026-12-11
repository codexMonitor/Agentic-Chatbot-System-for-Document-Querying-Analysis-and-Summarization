import importlib
import json
import socket
from pathlib import Path

import pytest

from doc_agent.config import Settings
from doc_agent.eval import runner
from doc_agent.eval.runner import main as run_eval
from doc_agent.nodes._utils import LLM_UNAVAILABLE
from doc_agent.services.llm import LLM_PROVIDERS, FakeLLM
from doc_agent.services.usage import record_llm_usage

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
COMMIT = "a" * 40


class OtherLLM(FakeLLM):
    """Routes everything to analysis and never mentions the key fact."""

    def invoke(self, prompt):
        super().invoke(prompt)
        return "analysis" if "### TASK: route" in prompt else "No idea."


class ThinkingLLM(FakeLLM):
    """Reports thinking tokens for answers but not for routing."""

    def invoke(self, prompt):
        answer = super().invoke(prompt)
        record_llm_usage(10, 5, None if "### TASK: route" in prompt else 40)
        return answer


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("compare_llms")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Dataset, documents, two fake providers and a blocked network."""

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.chdir(tmp_path)
    for name in list(runner.os.environ):
        if name.startswith("DOC_AGENT_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(LLM_PROVIDERS, "fakea", lambda settings: FakeLLM())
    monkeypatch.setitem(LLM_PROVIDERS, "fakeb", lambda settings: OtherLLM())
    monkeypatch.setenv("FAKEA_API_KEY", "not-a-real-key")
    monkeypatch.setenv("FAKEB_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        runner, "_git_state", lambda: {"commit": COMMIT, "uncommitted_changes": False}
    )
    docs = tmp_path / "docs-in"
    docs.mkdir()
    (docs / "notes.txt").write_text("Scrum organizes work into sprints.", encoding="utf-8")
    common = {"reference_answer": "Sprints.", "source_docs": ["notes.txt"]}
    rows = [
        {"id": "01", "question": "Summarize it.", "expected_intent": "summarize", **common},
        {
            "id": "02",
            "question": "What are Scrum sprints?",
            "expected_intent": "qa",
            "key_facts": ["sprints"],
            **common,
        },
        {"id": "03", "question": "Compare Scrum sprints.", "expected_intent": "analysis", **common},
    ]
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def evaluate(name, provider, *extra):
        out = tmp_path / f"{name}.json"
        args = ["--dataset", str(dataset), "--docs", str(docs), "--provider", provider]
        run_eval([*args, "--model", f"model-{provider}", "--out", str(out), *extra])
        return out

    evaluate.args = ["--dataset", str(dataset), "--docs", str(docs)]
    return evaluate


def edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_pipeline_writes_combined_and_per_question_tables(inputs, compare, tmp_path):
    a, b = inputs("a", "fakea"), inputs("b", "fakeb")
    edit(a, lambda d: d["usage"].update(llm_estimated_cost_usd=0.0125))
    settings = json.loads(b.read_text(encoding="utf-8"))["settings"]
    assert (settings["provider"], settings["model"]) == ("fakeb", "model-fakeb")
    assert settings["embedding_provider"] == "fake"
    out = tmp_path / "comparison.md"

    assert compare.main([str(a), str(b), "--out", str(out)]) == 0

    report = out.read_text(encoding="utf-8")
    assert "| Metric | model-fakea | model-fakeb |" in report
    assert "| Intent accuracy | 1.000 | 0.500 |" in report
    assert "| Key-fact answer rate | 1.000 | 0.000 |" in report
    assert "| LLM calls | 4 | 4 |" in report
    assert "| Median latency, router node (ms) |" in report
    # fakeb has no price: its cost is unknown, never zero.
    assert "| Estimated cost, chat LLM only (USD) | 0.012500 | n/a |" in report
    assert "| 02 | qa | qa | 1/1 |" in report
    assert (
        "- **02** (What are Scrum sprints?): intent: model-fakea = qa, model-fakeb = analysis"
        in report
    )
    assert "missing key facts: model-fakea = none, model-fakeb = sprints" in report
    assert "**03** (" not in report
    assert "Embeddings were kept fixed" in report
    assert "chat LLM only" in report
    assert "these runs are not directly comparable" not in report


def test_summary_runs_get_their_own_section(inputs, compare, tmp_path):
    runs = [inputs("a", "fakea"), inputs("b", "fakeb")]
    flags = ("--ids", "01", "--include-summarize")
    summaries = [inputs("sa", "fakea", *flags), inputs("sb", "fakeb", *flags)]
    out = tmp_path / "comparison.md"

    args = [*map(str, runs), "--summary", *map(str, summaries), "--out", str(out)]
    assert compare.main(args) == 0

    questions, summary = out.read_text(encoding="utf-8").split("\n## Summarization\n")
    assert "| 01 | summarize | summarize |" in summary
    assert "| 01 |" not in questions


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_sha256", "0" * 64),
        ("chunk_size", 800),
        ("k", 8),
        ("embedding_model", "other"),
        ("commit", "b" * 40),
    ],
)
def test_mismatch_is_refused_unless_allowed(inputs, compare, tmp_path, capsys, key, value):
    a, b = inputs("a", "fakea"), inputs("b", "fakeb")
    edit(b, lambda d: d["settings"].update({key: value}))
    out = tmp_path / "comparison.md"

    assert compare.main([str(a), str(b), "--out", str(out)]) == 1
    assert not out.exists()
    errors = capsys.readouterr().err
    assert f"Questions: {key}:" in errors
    assert json.dumps(value) in errors

    assert compare.main([str(a), str(b), "--out", str(out), "--allow-mismatch"]) == 0
    assert f"{key}:" in capsys.readouterr().err
    report = out.read_text(encoding="utf-8")
    assert "these runs are not directly comparable" in report
    assert f"- {key}:" in report


def test_unrecorded_conditions_and_dirty_code_are_mismatches(inputs, compare):
    runs = [compare.load_run(inputs("a", "fakea")), compare.load_run(inputs("b", "fakeb"))]
    assert compare.find_mismatches(runs) == []
    for run in runs:
        run["settings"]["commit"] = None
        run["settings"]["uncommitted_changes"] = True
    problems = compare.find_mismatches(runs)
    assert "commit: not recorded" in problems
    assert any(problem.startswith("uncommitted_changes") for problem in problems)
    runs[1]["results"].pop()
    assert any(problem.startswith("question ids") for problem in compare.find_mismatches(runs))


def test_failed_and_cut_off_answers_are_flagged(inputs, compare):
    runs = [compare.load_run(inputs("a", "fakea")), compare.load_run(inputs("b", "fakeb"))]
    assert compare.UNAVAILABLE == LLM_UNAVAILABLE
    runs[0]["results"][0]["answer"] = LLM_UNAVAILABLE
    runs[1]["settings"]["max_output_tokens"] = 1024
    runs[1]["results"][1]["usage"]["per_node"]["analysis"]["output_tokens"] = 1024
    report, _ = compare.build_report(runs)
    assert "| Failed answers (model unavailable) | 1 | 0 |" in report
    assert "model-fakea gave no answer to 02" in report
    assert "| Answers possibly cut off at the output cap | 0 | 1 |" in report
    assert "model-fakeb reached its output cap on 03" in report


def test_real_report_path_rejects_fake_results(inputs, compare, tmp_path):
    inputs("a", "fake")
    with pytest.raises(SystemExit):
        compare.main([str(tmp_path / "a.json"), str(tmp_path / "a.json")])
    assert not (tmp_path / "docs" / "llm-comparison.md").exists()


def test_unconfigured_provider_fails_before_any_work(inputs, tmp_path, capsys):
    with pytest.raises(SystemExit):
        inputs("x", "anthropic")
    assert "anthropic provider not configured: ANTHROPIC_API_KEY is missing" in (
        capsys.readouterr().err
    )
    with pytest.raises(SystemExit):
        inputs("x", "nope")
    assert "Unknown provider 'nope'" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_ids_select_questions_and_guard_mistakes(inputs, capsys):
    data = json.loads(inputs("a", "fakea", "--ids", "03, 02").read_text(encoding="utf-8"))
    assert [row["id"] for row in data["results"]] == ["02", "03"]
    for ids, message in (("99", "not in the dataset: 99"), ("01", "add --include-summarize")):
        with pytest.raises(SystemExit):
            inputs("b", "fakea", "--ids", ids)
        assert message in capsys.readouterr().err


def test_default_output_name_records_provider_and_model(inputs, tmp_path):
    run_eval([*inputs.args, "--provider", "fakea", "--model", "vendor/model-1.5", "--ids", "02"])
    (path,) = (tmp_path / "eval" / "results").iterdir()
    assert path.name.endswith("Z-fakea-vendor-model-1.5.json")


def test_anthropic_run_records_its_own_model_not_the_gemini_one():
    settings = Settings(
        llm_provider="anthropic", llm_model="gemini-x", anthropic_model="claude-haiku-5-5"
    )
    assert runner._chat_model(settings) == "claude-haiku-5-5"
    assert "claude-haiku-5-5" in runner._default_out_path(settings).name


COST_ROW = "| Estimated cost, chat LLM only, including thinking (USD) \\* |"


def test_thinking_tokens_reach_the_results_and_the_report(inputs, compare, monkeypatch, tmp_path):
    monkeypatch.setitem(LLM_PROVIDERS, "fakeb", lambda settings: ThinkingLLM())
    a, b = inputs("a", "fakea"), inputs("b", "fakeb")
    data = json.loads(b.read_text(encoding="utf-8"))
    question = data["results"][0]["usage"]
    for usage, tokens, calls in (
        (data["usage"], 80, 2),
        (data["usage"]["per_node"]["qa"], 40, 1),
        (data["usage"]["per_node"]["router"], None, 0),
        (question, 40, 1),
        (question["per_node"]["qa"], 40, 1),
    ):
        assert usage["thinking_tokens"] == tokens
        assert usage["thinking_tokens_reported_calls"] == calls
    for usage in (data["usage"], question):
        assert "llm_estimated_cost_with_thinking_usd" in usage
    edit(a, lambda d: d["usage"].update(llm_estimated_cost_with_thinking_usd=0.0125))
    out = tmp_path / "comparison.md"

    assert compare.main([str(a), str(b), "--out", str(out)]) == 0

    report = out.read_text(encoding="utf-8")
    assert (
        "| Thinking tokens \\* | n/a (0 of 4 calls reported) | 80 (2 of 4 calls reported) |"
        in report
    )
    assert f"{COST_ROW} 0.012500 | n/a |" in report
    assert "| Output tokens \\* |" in report
    assert "\n\\* Gemini's thinking tokens are on top of its output tokens" in report
    assert "raw output tokens are not directly comparable" in report


def test_old_results_files_still_load(compare, tmp_path):
    saved = SCRIPTS.parent / "eval" / "results"
    out = tmp_path / "comparison.md"
    files = [str(saved / name) for name in ("baseline.json", "final.json")]

    assert compare.main([*files, "--out", str(out), "--allow-mismatch"]) == 0

    report = out.read_text(encoding="utf-8")
    assert "| Thinking tokens \\* | n/a (not recorded) | n/a (not recorded) |" in report
    assert f"{COST_ROW} n/a | n/a |" in report
