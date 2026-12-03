import pytest

from doc_agent.prompts import SUMMARIZE_CHUNK, SUMMARIZE_REDUCE
from doc_agent.services.llm import FakeLLM


@pytest.mark.parametrize(
    ("prompt", "task", "placeholder"),
    [
        (SUMMARIZE_CHUNK, "summarize_chunk", "{chunk}"),
        (SUMMARIZE_REDUCE, "summarize_reduce", "{partials}"),
    ],
)
def test_summary_prompts_keep_task_header_and_state_the_quality_rules(prompt, task, placeholder):
    header, separator, payload = prompt.partition("\n---\n")
    assert header == f"### TASK: {task}" or header.startswith(f"### TASK: {task}\n")
    assert separator and payload == placeholder
    for phrase in (
        "Output only the summary",
        "no preamble",
        "future potential",
        "never as an achieved result",
        "one language only",
        "never add a translation",
        "references, acknowledgments, author contributions, funding and declarations",
        "plain text",
        "never LaTeX",
    ):
        assert phrase in header


def test_summary_prompts_do_not_ask_for_a_language_statement_or_mention_partial_summaries():
    for prompt in (SUMMARIZE_CHUNK, SUMMARIZE_REDUCE):
        lowered = prompt.lower()
        assert "partial summaries" not in lowered
        assert "state the language" not in lowered


def test_fake_llm_still_answers_formatted_summary_prompts():
    chunk = FakeLLM().invoke(
        SUMMARIZE_CHUNK.format(chunk="alpha beta", language_instruction="Write in English.")
    )
    reduce = FakeLLM().invoke(
        SUMMARIZE_REDUCE.format(partials="- one\n- two", language_instruction="Write in English.")
    )
    assert chunk.startswith("[fake-llm:summarize_chunk]")
    assert reduce.startswith("[fake-llm:summarize_reduce]")
