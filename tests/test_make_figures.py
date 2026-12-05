import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
FIGURES = (
    "fig-eval-baseline-vs-final.png",
    "fig-latency-per-node.png",
    "fig-cost-study.png",
)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_figures_use_saved_values_and_skip_missing_inputs(tmp_path):
    baseline = tmp_path / "baseline.json"
    final = tmp_path / "final.json"
    out = tmp_path / "figures"
    _write(baseline, {"metrics": {"intent_accuracy": 0.5, "retrieval_hit_rate": 1}})
    _write(
        final,
        {
            "metrics": {
                "intent_accuracy": 0.75,
                "retrieval_hit_rate": 1,
                "key_fact_answer_rate": 0.8,
                "key_fact_context_rate": 0.9,
                "avg_latency_ms": {"per_node": {"qa": 123}},
            }
        },
    )
    results = tmp_path / "eval" / "results"
    _write(
        results / "cost-baseline.json",
        {
            "counts": {"llm_calls_actual": 3},
            "usage": {
                "llm_estimated_cost_usd": 0.25,
                "per_node": {"qa": {"estimated_cost_usd": 100}},
            },
        },
    )
    _write(
        results / "cost-group16.json",
        {
            "counts": {"llm_calls_actual": 2},
            "usage": {
                "per_node": {
                    "router": {"estimated_cost_usd": 0.01},
                    "summarize": {"estimated_cost_usd": 0.02},
                }
            },
        },
    )
    _write(
        results / "cost-group16-v2-FAILED.json",
        {"counts": {"llm_calls_actual": 999}, "usage": {"llm_estimated_cost_usd": 999}},
    )
    command = [
        sys.executable,
        str(SCRIPT),
        "--baseline",
        str(baseline),
        "--final",
        str(final),
        "--out",
        str(out),
    ]
    run = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "Baseline key_fact_answer_rate: n/a" in run.stdout
    assert "Baseline per-node latency unavailable; plotting final only." in run.stdout
    assert "Final qa: 123.00 ms" in run.stdout
    assert "calls=3.0, LLM cost=0.2500000 USD (llm_estimated_cost_usd)" in run.stdout
    assert "calls=2.0, LLM cost=0.0300000 USD (sum of per-node estimated_cost_usd)" in run.stdout
    assert "Skipping optional cost input:" in run.stdout
    sources = (out / "figures-sources.md").read_text(encoding="utf-8")
    assert str(baseline) in sources and str(final) in sources
    assert "cost-baseline.json" in sources and "cost-group16.json" in sources
    assert "cost-group16-v2-FAILED.json" not in sources
    assert "cost-chunk800.json" not in sources
    assert "--baseline" in sources and "--final" in sources and "--out" in sources
    hashes = []
    for name in FIGURES:
        contents = (out / name).read_bytes()
        assert contents.startswith(b"\x89PNG\r\n\x1a\n")
        hashes.append(hashlib.sha256(contents).digest())
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert hashes == [hashlib.sha256((out / name).read_bytes()).digest() for name in FIGURES]


def test_incomplete_cost_and_missing_node_are_not_zero(tmp_path):
    baseline = tmp_path / "baseline.json"
    final = tmp_path / "final.json"
    _write(baseline, {"metrics": {"avg_latency_ms": {"per_node": {"router": 5}}}})
    _write(final, {"metrics": {"avg_latency_ms": {"per_node": {"qa": 10}}}})
    _write(
        tmp_path / "eval" / "results" / "cost-baseline.json",
        {
            "counts": {"llm_calls_actual": 1},
            "usage": {"per_node": {"qa": {"estimated_cost_usd": None}}},
        },
    )
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--baseline", str(baseline), "--final", str(final)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Baseline qa: n/a" in run.stdout
    assert "Final router: n/a" in run.stdout
    assert "LLM cost=n/a USD (unavailable (incomplete per-node costs))" in run.stdout


def test_missing_matplotlib_has_install_guidance(tmp_path):
    run = subprocess.run(
        [sys.executable, "-S", str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": ""},
    )
    assert run.returncode != 0
    assert 'pip install -e ".[figures]"' in run.stderr
