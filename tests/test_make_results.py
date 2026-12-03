import json
import subprocess
import sys
from pathlib import Path


def test_make_results_reports_json_metrics_missing_values_and_command(tmp_path):
    baseline = {
        "settings": {
            "chunk_size": 500,
            "chunk_overlap": 50,
            "k": 4,
            "provider": "gemini",
            "model": "baseline-model",
            "vector_store": "chroma",
            "docs": r"eval\docs",
        },
        "counts": {"llm_calls_expected": 28, "llm_calls_actual": 28},
        "metrics": {
            "intent_accuracy": 0.857142,
            "retrieval_hit_rate": 1,
            "invalid_citation_rate": 0,
            "avg_latency_ms": {
                "per_question": 900.5,
                "per_node": {"qa": 201.4},
            },
        },
        "results": [{"latency_ms": 1000}, {"latency_ms": 2000}],
    }
    final = {
        "settings": {
            **baseline["settings"],
            "summarize_group_size": 16,
            "summarize_skip_references": True,
        },
        "counts": {"llm_calls_expected": 22, "llm_calls_actual": 21},
        "usage": {
            "input_tokens": 1234,
            "output_tokens": 321,
            "estimated_cost_usd": None,
            "llm_estimated_cost_usd": 0.01234567,
            "language_retries": 2,
        },
        "metrics": {
            "intent_accuracy": 0.928571,
            "retrieval_hit_rate": 0.95,
            "key_fact_answer_rate": 0.875,
            "key_fact_context_rate": 1,
            "invalid_citation_rate": 0.025,
            "avg_latency_ms": {
                "per_question": 800.2,
                "per_node": {"qa": 150.6},
            },
        },
        "results": [{"latency_ms": 1200}, {"latency_ms": 1600}],
    }
    baseline_path = tmp_path / "baseline.json"
    final_path = tmp_path / "final.json"
    output_path = tmp_path / "results.md"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    final_path.write_text(json.dumps(final), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "make_results.py"),
            "--baseline",
            str(baseline_path),
            "--final",
            str(final_path),
            "--output",
            str(output_path),
        ],
        check=True,
    )

    report = output_path.read_text(encoding="utf-8")
    assert "| Intent accuracy | 0.857 | 0.929 |" in report
    assert "| Key-fact answer rate | n/a | 0.875 |" in report
    assert "| Key-fact context rate | n/a | 1.000 |" in report
    assert "| Median latency per question (ms; from question results) | 1500 | 1400 |" in report
    assert "| Median latency per node — qa (ms) | n/a | n/a |" in report
    assert "| Mean latency per node — qa (ms; JSON aggregate) | 201 | 151 |" in report
    assert "| Expected LLM calls | 28 | 22 |" in report
    assert "| Actual LLM calls | 28 | 21 |" in report
    assert "| Input tokens | n/a | 1234 |" in report
    assert "| Estimated cost (USD) | n/a | n/a |" in report
    assert "| LLM-only estimated cost (USD) | n/a | 0.01234567 |" in report
    assert "| Language retries | n/a | 2 |" in report
    assert "## Differences between the runs" in report
    assert "`summarize_skip_references`: `n/a` → `true`" in report
    assert "## How to reproduce" in report
    assert "does not record the embedding provider/model" in report
    assert "$env:DOC_AGENT_SUMMARIZE_GROUP_SIZE = \"16\"" in report
    assert "$env:DOC_AGENT_SUMMARIZE_SKIP_REFERENCES = \"true\"" in report
    assert (
        "python -m doc_agent.eval --dataset 'eval\\dataset.jsonl' --docs 'eval\\docs' "
        "--k 4 --chunk-size 500 --chunk-overlap 50 "
        "--out 'eval\\results\\final.json'"
    ) in report
