import pytest

from doc_agent.nodes._cleanup import clean_summary, latex_to_plain, strip_meta
from doc_agent.nodes.summarize import make_summarize
from doc_agent.services.vectorstore import InMemoryVectorStore


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Here is a coherent, consolidated summary combining the notes:\n\nThe beam is 5 kA.",
            "The beam is 5 kA.",
        ),
        ("Here's the summary: The beam is 5 kA.", "The beam is 5 kA."),
        ("Below is a summary of the text:\nAlpha.", "Alpha."),
        (
            "The beam is 5 kA. (written in English, matching the majority language of the inputs)",
            "The beam is 5 kA.",
        ),
        ("Chùm tia mạnh. (viết bằng tiếng Việt, theo ngôn ngữ chính)", "Chùm tia mạnh."),
        # Conservative: real content is untouched.
        ("Here is the thing: the summary is wrong.", "Here is the thing: the summary is wrong."),
        (
            "Here is why we care\nabout summary: it matters.",
            "Here is why we care\nabout summary: it matters.",
        ),
        ("The laser (in Vietnam) works.", "The laser (in Vietnam) works."),
        (
            "The method (see Fig. 2) works (in English labs).",
            "The method (see Fig. 2) works (in English labs).",
        ),
        ("Tóm tắt: chùm tia đạt 5 kA.", "Tóm tắt: chùm tia đạt 5 kA."),
    ],
)
def test_strip_meta(raw, expected):
    assert strip_meta(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"Energy was $7.6 \pm 1.3\text{ nJ}$ here.", "Energy was 7.6 ± 1.3 nJ here."),
        (r"Size $5 \times 10^{-3}$ m", "Size 5 × 10⁻³ m"),
        (r"About $\sim 10^6$ electrons", "About ~ 10⁶ electrons"),
        (r"Current $I_{p} = 3$ kA", "Current I_p = 3 kA"),
        (r"Area $\text{cm}^2$", "Area cm²"),
        (r"Rate $x^{ab}$", "Rate x^(ab)"),
        (r"Rate $x^y$", "Rate x^y"),
        (r"Value $1\,\mu\text{m}$", "Value 1 μm"),
        (r"Two $a \pm b$ and $c \times d$", "Two a ± b and c × d"),
        # Left alone: currency, code-like text, unknown LaTeX, no backslash/^/_ markers.
        ("It costs $5 and $10 in total.", "It costs $5 and $10 in total."),
        ("Between $5 and $10 or $20_000 and $30", "Between $5 and $10 or $20_000 and $30"),
        ("Set $HOME and $PATH_DIR now", "Set $HOME and $PATH_DIR now"),
        ("Use `$x_1$ and $y^2$` literally", "Use `$x_1$ and $y^2$` literally"),
        (r"Unknown $\frac{a}{b}$ stays", r"Unknown $\frac{a}{b}$ stays"),
        ("Plain $x$ stays", "Plain $x$ stays"),
        ("Giá $5 là rẻ; $ 7_0 $ không đổi", "Giá $5 là rẻ; $ 7_0 $ không đổi"),
        (r"Nhiệt độ $3 \times 10^{4}$ K của chùm tia", "Nhiệt độ 3 × 10⁴ K của chùm tia"),
        ("Không có công thức: 7.6 ± 1.3 nJ", "Không có công thức: 7.6 ± 1.3 nJ"),
    ],
)
def test_latex_to_plain(raw, expected):
    assert latex_to_plain(raw) == expected


def test_clean_summary_combines_both_steps_and_is_idempotent():
    raw = "Here is the final summary:\n" + r"Pulse $7.6 \pm 1.3\text{ nJ}$ (written in English)"
    cleaned = clean_summary(raw)
    assert cleaned == "Pulse 7.6 ± 1.3 nJ"
    assert clean_summary(cleaned) == cleaned


class LeakyLLM:
    def invoke(self, prompt: str) -> str:
        if "### TASK: summarize_chunk" in prompt:
            return r"Here is the summary: energy $2 \times 3$ nJ"
        return "Here is a consolidated summary:\nMerged. (written in English)"


def test_summarize_node_cleans_answers_but_other_text_is_not_touched():
    store = InMemoryVectorStore()
    store.add("doc.txt", ["one", "two"])
    result = make_summarize(LeakyLLM(), store)({"messages": []})
    assert result["answer"] == "Merged."
