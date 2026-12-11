import json
import logging
import unicodedata
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from doc_agent.nodes._language import detect_document_language, detect_language, wrong_language
from doc_agent.nodes.analysis import make_analysis
from doc_agent.nodes.chat import make_chat
from doc_agent.nodes.qa import make_qa
from doc_agent.nodes.summarize import make_summarize
from doc_agent.services.usage import add_summary_counts, aggregate_usage
from doc_agent.services.vectorstore import InMemoryVectorStore

GERMAN = "Die Antwort ist nicht in den Dokumenten, und das ist der Grund für die Annahme von [1]."
ENGLISH = "The answer is that the beam energy was 4 MeV, which is stated in the paper [1]."
VIETNAMESE = "Năng lượng của chùm tia là 4 MeV theo tài liệu [1]."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What is the beam energy?", "en"),
        ("Năng lượng chùm tia là bao nhiêu?", "vi"),
        ("tom tat tai lieu nay", "vi"),
        ("cac khong nao cua tai lieu", "vi"),
        ("What does Hà Nội mean in this report?", "en"),
        ("Who is Nguyễn Dũng?", "en"),
        ("Did Nguyễn Dũng work with Trần Hà on the laser?", "en"),
        ("What is the beam energy in the Hà Nội study?", "en"),
        ("Scrum là gì?", "vi"),
        ("Scrum la gi?", "vi"),
        ("tai sao chirp lai quan trong", "vi"),
        ("Tại sao chirp lại quan trọng?", "vi"),
        ("Tóm tắt tài liệu này", "vi"),
        ("What is the beam energy và why?", "en"),
        ("Please summarize the file", "en"),
        ("", "en"),
        ("   ", "en"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("xin chào", "vi"),
        ("Xin chào!", "vi"),
        ("XIN CHÀO", "vi"),
        (unicodedata.normalize("NFD", "xin chào"), "vi"),
        ("chào bạn", "vi"),
        ("cảm ơn", "vi"),
        ("giúp tôi", "vi"),
        ("xin chao", "vi"),
        ("cam on", "vi"),
        ("hello", "en"),
        ("bonjour", "en"),
        ("voilà", "en"),
        ("là-bas", "en"),
        ("chao", "en"),
        ("Turn the cam on", "en"),
        ("gas nào sẽ bị ion hóa để tạo plasma", "vi"),
        # Known limit: only "nao" is a listed word, and one unaccented word is not enough.
        ("gas nao bi ion hoa", "en"),
        ("hello bạn", "vi"),
        ("Explain chirp giúp tôi", "vi"),
        ("What does the greeting xin chào mean?", "en"),
    ],
)
def test_detect_language_of_short_messages(text, expected):
    assert detect_language(text) == expected


def test_vietnamese_greeting_is_answered_in_vietnamese():
    llm = ScriptedLLM("Xin chào!")
    make_chat(llm)(_ask("xin chào"))
    assert "\nTrả lời bằng tiếng Việt.\n---\n" in llm.prompts[0]


def test_every_evaluation_question_is_still_pinned_to_english():
    folder = Path(__file__).parents[1] / "eval"
    questions = [
        json.loads(line)["question"]
        for path in folder.glob("*dataset*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(questions) >= 15
    assert {detect_language(question) for question in questions} == {"en"}


def test_document_language_ignores_a_single_vietnamese_name():
    english = "The experiment by Nguyễn used a laser with a pulse length of 30 fs. " * 5
    assert detect_document_language(english) == "en"
    assert detect_document_language("Tài liệu này mô tả hệ thống đo năng lượng.") == "vi"
    assert detect_document_language("") == "en"


def test_wrong_language_flags_only_clear_mismatches():
    assert wrong_language(GERMAN, "en")
    assert wrong_language(ENGLISH, "vi")
    assert wrong_language(VIETNAMESE + " " + VIETNAMESE, "en")
    assert not wrong_language(ENGLISH, "en")
    assert not wrong_language(VIETNAMESE, "vi")
    assert not wrong_language("Not in the documents.", "en")
    assert not wrong_language("", "en")


class ScriptedLLM:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def _store() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    store.add("paper.pdf", ["The beam energy was 4 MeV."])
    return store


def _ask(question: str) -> dict:
    return {"messages": [HumanMessage(content=question)]}


def test_prompts_end_with_the_pinned_instruction_and_keep_the_task_header():
    llm = ScriptedLLM(ENGLISH)
    make_qa(llm, _store())(_ask("What was the beam energy?"))
    make_analysis(llm, _store())(_ask("Compare the beam energy"))
    vi_store = InMemoryVectorStore()
    vi_store.add("paper.pdf", ["Năng lượng chùm tia là 4 MeV."])
    make_qa(llm, vi_store)(_ask("Năng lượng chùm tia là bao nhiêu?"))

    assert llm.prompts[0].startswith("### TASK: qa\n")
    assert llm.prompts[0].endswith("\nAnswer in English.")
    assert llm.prompts[1].startswith("### TASK: analysis\n")
    assert llm.prompts[1].endswith("\nAnswer in English.")
    assert llm.prompts[2].endswith("\nTrả lời bằng tiếng Việt.")


def test_chat_prompt_pins_the_language_inside_the_header():
    llm = ScriptedLLM("Hello!")
    make_chat(llm)(_ask("Hello"))
    make_chat(llm)(_ask("Xin chào, bạn làm được gì?"))

    for prompt, line in zip(
        llm.prompts, ("Answer in English.", "Trả lời bằng tiếng Việt."), strict=True
    ):
        header, _, payload = prompt.partition("\n---\n")
        assert header.startswith("### TASK: chat\n")
        assert header.endswith("\n" + line)
        assert payload


def test_summarize_prompts_pin_the_document_language():
    english = InMemoryVectorStore()
    english.add("a.txt", ["The laser pulse length was 30 fs and the density was low."])
    vietnamese = InMemoryVectorStore()
    vietnamese.add("b.txt", ["Tài liệu này mô tả hệ thống đo năng lượng của chùm tia."])

    for store, line in (
        (english, "Write the summary in English."),
        (vietnamese, "Viết bản tóm tắt bằng tiếng Việt."),
    ):
        llm = ScriptedLLM("A summary.")
        make_summarize(llm, store)(_ask("Summarize"))
        assert llm.prompts[0].startswith("### TASK: summarize_chunk\n")
        assert line in llm.prompts[0].partition("\n---\n")[0]


@pytest.mark.parametrize("maker", [make_qa, make_analysis])
def test_wrong_language_answer_is_retried_once_and_counted(maker):
    llm = ScriptedLLM(GERMAN, ENGLISH)

    result = maker(llm, _store())(_ask("What was the beam energy?"))

    assert result["answer"] == ENGLISH
    assert result["language_retries"] == 1
    assert len(llm.prompts) == 2
    assert llm.prompts[0] == llm.prompts[1]


def test_correct_language_is_not_retried():
    llm = ScriptedLLM(ENGLISH)

    result = make_qa(llm, _store())(_ask("What was the beam energy?"))

    assert result["language_retries"] == 0
    assert len(llm.prompts) == 1


def test_persistent_mismatch_returns_answer_and_warns_without_content(caplog):
    llm = ScriptedLLM(GERMAN)

    with caplog.at_level(logging.WARNING):
        result = make_qa(llm, _store())(_ask("What was the beam energy?"))

    assert result["answer"] == GERMAN
    assert result["language_retries"] == 1
    assert len(llm.prompts) == 2
    warnings = [r.getMessage() for r in caplog.records if "language" in r.getMessage()]
    assert warnings == ["node=qa answer language still differs after retry"]


def test_language_retries_are_recorded_in_usage():
    turn = add_summary_counts({"llm_calls": 2}, {"intent": "qa", "language_retries": 1})
    chat = add_summary_counts({"llm_calls": 1}, {"intent": "chat", "language_retries": 1})

    assert turn["language_retries"] == 1
    assert chat["language_retries"] == 0
    assert aggregate_usage([turn, chat, {"llm_calls": 3}])["language_retries"] == 1
