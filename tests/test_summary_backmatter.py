import logging

import pytest

from doc_agent.nodes._backmatter import drop_back_matter
from doc_agent.nodes.summarize import make_summarize
from doc_agent.services.base import Chunk
from doc_agent.services.vectorstore import InMemoryVectorStore

BODY = [
    f"Body paragraph {i} discusses beam energy, bunch length and plasma density." for i in range(6)
]
ENTRIES = [
    "[1] A. Author et al., Nature 1, 1 (2020). doi:10.1038/abc123 [2] B. Author, Phys. Rev. [3] C.",
    "[4] D. Author, Science 2 https://doi.org/10.1000/xyz [5] E. Author, Opt. Lett. [6] F.",
    "[7] G. Author, 10.1103/PhysRevX.1.001 [8] H. Author, https://arxiv.org/abs/1 [9] I.",
]


def chunks_of(texts, source="paper.txt"):
    return [Chunk(text, source, position) for position, text in enumerate(texts)]


@pytest.mark.parametrize(
    "heading",
    [
        "References",
        "REFERENCES",
        "Bibliography",
        "Tài liệu tham khảo",
        "TÀI LIỆU THAM KHẢO",
        "## References",
        "7. References",
        "References:",
    ],
)
def test_trailing_references_are_dropped(heading):
    chunks = chunks_of([*BODY, heading + "\n" + ENTRIES[0], *ENTRIES[1:]])
    kept, skipped = drop_back_matter(chunks)
    assert kept == chunks[: len(BODY)]
    assert skipped == 3


def test_acknowledgments_before_references_are_dropped_too():
    chunks = chunks_of(
        [*BODY, "Acknowledgments\nWe thank the facility staff for support.", *ENTRIES]
    )
    kept, skipped = drop_back_matter(chunks)
    assert kept == chunks[: len(BODY)]
    assert skipped == 4


def test_extended_data_after_main_text_is_dropped():
    chunks = chunks_of([*BODY, "Extended Data\n" + ENTRIES[0], *ENTRIES[1:]])
    assert drop_back_matter(chunks)[1] == 3


def test_heading_chunk_with_body_text_before_it_is_kept():
    mixed = BODY[0] + " The final results agree with simulations.\nReferences\n" + ENTRIES[0]
    chunks = chunks_of([*BODY, mixed, *ENTRIES[1:]])
    kept, skipped = drop_back_matter(chunks)
    assert kept == chunks[: len(BODY) + 1]
    assert skipped == 2


def test_numbered_entries_after_heading_on_same_line_count_as_heading():
    chunks = chunks_of([*BODY, "References [1] " + ENTRIES[0], *ENTRIES[1:]])
    assert drop_back_matter(chunks)[1] == 3


def test_document_without_back_matter_is_unchanged():
    chunks = chunks_of(BODY)
    assert drop_back_matter(chunks) == (chunks, 0)


def test_body_mentioning_references_is_never_cut():
    texts = [
        *BODY,
        "Several references are discussed in the text, see the references section below.",
        "References to prior work [1] show the idea is old.",
        "The bibliography of the field is large; Acknowledgments appear elsewhere.",
        *BODY,
    ]
    chunks = chunks_of(texts)
    assert drop_back_matter(chunks) == (chunks, 0)


def test_heading_alone_without_reference_like_tail_is_not_cut():
    chunks = chunks_of([*BODY, "References\nSee the supplementary notes.", *BODY])
    assert drop_back_matter(chunks) == (chunks, 0)


def test_references_heading_in_the_middle_of_a_body_is_not_cut():
    chunks = chunks_of([*BODY, "References\n" + ENTRIES[0], *BODY, *BODY])
    kept, skipped = drop_back_matter(chunks)
    assert skipped == 0 and kept == chunks


def test_each_source_is_trimmed_separately_and_order_is_preserved():
    first = chunks_of([*BODY, "References\n" + ENTRIES[0], *ENTRIES[1:]], "a.txt")
    second = chunks_of(BODY, "b.txt")
    mixed = [second[0], first[0], *second[1:], *first[1:]]
    kept, skipped = drop_back_matter(mixed)
    assert skipped == 3
    assert kept == [chunk for chunk in mixed if chunk.source == "b.txt" or chunk.position < 6]


class RecordingLLM:
    def __init__(self):
        self.chunk_prompts = []

    def invoke(self, prompt):
        header, _, payload = prompt.partition("\n---\n")
        if "summarize_chunk" in header:
            self.chunk_prompts.append(payload)
            return "S"
        return "merged"


def summarize(skip, caplog):
    store = InMemoryVectorStore()
    store.add("paper.txt", [*BODY, "References\n" + ENTRIES[0], *ENTRIES[1:]])
    llm = RecordingLLM()
    with caplog.at_level(logging.INFO):
        result = make_summarize(llm, store, skip_references=skip)({"messages": []})
    return llm, result


def test_summarize_node_skips_back_matter_only_when_enabled_and_logs_the_count(caplog):
    llm, result = summarize(True, caplog)
    assert len(llm.chunk_prompts) == len(BODY)
    assert len(result["context"]) == len(BODY)
    assert "skipped 3 back-matter chunks" in caplog.text
    assert not any("[1]" in prompt for prompt in llm.chunk_prompts)

    caplog.clear()
    llm, result = summarize(False, caplog)
    assert len(llm.chunk_prompts) == len(BODY) + 3
    assert "back-matter" not in caplog.text
