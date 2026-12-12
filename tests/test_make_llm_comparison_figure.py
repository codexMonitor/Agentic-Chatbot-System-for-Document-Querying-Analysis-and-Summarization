import copy
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_llm_comparison_figure.py"


def _usage(cost, calls, retries, input_tokens, output_tokens, thinking):
    return {
        "llm_estimated_cost_usd": cost,
        "llm_calls": calls,
        "retries": retries,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking,
    }


def _qa(model, usage, missing):
    return {
        "settings": {"model": model},
        "usage": usage,
        "results": [
            {
                "intent": "qa",
                "expected_intent": "qa",
                "key_facts": ["a", "b", "c"],
                "missing_key_facts": {"answer": missing, "context": []},
            },
            {
                "intent": "analysis",
                "expected_intent": "qa",
                "key_facts": ["d", "e"],
                "missing_key_facts": {"answer": [], "context": []},
            },
            {"intent": "qa", "expected_intent": "qa"},
        ],
    }


FILES = {
    "llm-gemini.json": _qa("fake-gemini", _usage(0.0123, 7, 1, 1500, 250, None), ["a"]),
    "llm-claude.json": _qa("fake-claude", _usage(0.0045, 6, 0, 2100, 900, 400), []),
    "llm-summary-gemini.json": {"usage": _usage(0.031, 40, 3, 12000, 3000, None)},
    "llm-summary-claude.json": {"usage": _usage(0.022, 37, 0, 18000, 9000, 5000)},
}


@pytest.fixture
def module(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    return importlib.import_module("make_llm_comparison_figure")


def _results(tmp_path, files=FILES):
    results = tmp_path / "results"
    results.mkdir(parents=True)
    for name, value in files.items():
        (results / name).write_text(json.dumps(value), encoding="utf-8")
    return results


def _run(tmp_path, results, out):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--results", str(results), "--out", str(out)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_writes_300_dpi_png_of_page_width(tmp_path):
    from PIL import Image

    out = tmp_path / "figures" / "fig.png"
    run = _run(tmp_path, _results(tmp_path), out)
    assert run.returncode == 0, run.stderr
    with Image.open(out) as image:
        assert image.format == "PNG"
        dpi = image.info["dpi"][0]
        assert dpi == pytest.approx(300, abs=0.5)
        assert 6.0 <= image.size[0] / dpi <= 6.6
    assert "QA: cost=0.0123000 USD, calls=7, retries=1" in run.stdout
    assert "Key facts in answer: 4/5; routing correct: 2/3" in run.stdout
    sources = (out.parent / "fig-sources.md").read_text(encoding="utf-8")
    assert "llm-summary-claude.json" in sources
    assert "make_llm_comparison_figure.py" in sources


def test_values_come_from_the_files(module, tmp_path):
    gemini, claude = module.load_values(_results(tmp_path))
    assert gemini.model == "fake-gemini"
    assert gemini.qa == module.Usage(0.0123, 7, 1, 1500, 250, None)
    assert gemini.summary == module.Usage(0.031, 40, 3, 12000, 3000, None)
    assert claude.qa == module.Usage(0.0045, 6, 0, 2100, 900, 400)
    assert claude.summary == module.Usage(0.022, 37, 0, 18000, 9000, 5000)
    # The row without key facts counts toward routing only.
    assert (gemini.key_facts_found, gemini.key_facts_total) == (4, 5)
    assert (claude.key_facts_found, claude.key_facts_total) == (5, 5)
    assert (gemini.routed_correctly, gemini.questions) == (2, 3)


def test_footnote_names_pricing_and_thinking(module, tmp_path):
    text = module.footnote(module.load_values(_results(tmp_path)))
    assert "docs/pricing.json" in text
    assert "Gemini did not report thinking tokens in these runs." in text
    assert "Claude output includes thinking (QA 400, Summary 5.0k)." in text


@pytest.mark.parametrize(
    ("name", "keys", "message"),
    [
        ("llm-claude.json", ("usage", "retries"), "llm-claude.json: missing field usage.retries"),
        (
            "llm-summary-gemini.json",
            ("usage", "input_tokens"),
            "llm-summary-gemini.json: missing field usage.input_tokens",
        ),
        ("llm-gemini.json", ("settings", "model"), "llm-gemini.json: missing field settings.model"),
    ],
)
def test_missing_field_fails_with_clear_message(tmp_path, name, keys, message):
    files = copy.deepcopy(FILES)
    parent = files[name]
    for key in keys[:-1]:
        parent = parent[key]
    del parent[keys[-1]]
    out = tmp_path / "fig.png"
    run = _run(tmp_path, _results(tmp_path, files), out)
    assert run.returncode == 1
    assert message in run.stderr
    assert not out.exists()


def test_null_cost_and_missing_key_fact_results_are_not_guessed(module, tmp_path):
    files = copy.deepcopy(FILES)
    files["llm-claude.json"]["usage"]["llm_estimated_cost_usd"] = None
    del files["llm-gemini.json"]["results"][0]["missing_key_facts"]
    with pytest.raises(ValueError, match=r"missing field missing_key_facts"):
        module.load_values(_results(tmp_path, files))
    del files["llm-gemini.json"]["results"][0]["key_facts"]
    with pytest.raises(ValueError, match=r"usage\.llm_estimated_cost_usd is null"):
        module.load_values(_results(tmp_path / "second", files))


def test_missing_results_file_is_reported(tmp_path):
    files = {k: v for k, v in FILES.items() if k != "llm-summary-claude.json"}
    run = _run(tmp_path, _results(tmp_path, files), tmp_path / "fig.png")
    assert run.returncode == 1
    assert "missing results file:" in run.stderr
    assert "llm-summary-claude.json" in run.stderr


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
