"""Deterministic clean-up of summarize answers: no LLM calls, conservative patterns."""

import re

_LEADING_META = re.compile(
    r"^\s*(?:here(?:'s| is| are)|below is)\b[^:\n]{0,200}\bsummar(?:y|ies)\b[^:\n]{0,200}:"
    r"[ \t]*\n*",
    re.IGNORECASE,
)
_TRAILING_NOTE = re.compile(
    r"\s*\(\s*(?:written|in|language|viết)\b[^()\n]{0,150}"
    r"\b(?:english|vietnamese|german|language|inputs?|tiếng)\b[^()\n]{0,150}\)\s*$",
    re.IGNORECASE,
)

_CODE_SPAN = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
_MATH_SPAN = re.compile(r"(?<![\\$\w])\$(?=\S)([^$\n]*?\S)\$(?!\d)")
_TEXT_CMD = re.compile(
    r"\\(?:text|textrm|textit|textbf|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}"
)
_SCRIPT = re.compile(r"([\^_])(?:\{([^{}]*)\}|([A-Za-z0-9+\-]))")
_COMMAND = re.compile(r"\\[A-Za-z]+")

_SYMBOLS = {
    r"\pm": "±",
    r"\mp": "∓",
    r"\times": "×",
    r"\sim": "~",
    r"\approx": "≈",
    r"\cdot": "·",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\mu": "μ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\lambda": "λ",
    r"\sigma": "σ",
    r"\pi": "π",
    r"\Delta": "Δ",
    r"\Omega": "Ω",
    r"\%": "%",
    r"\,": " ",
    r"\;": " ",
    r"\:": " ",
    r"\!": "",
    "\\ ": " ",
}
_SYMBOL_RE = re.compile(
    "|".join(re.escape(name) + (r"(?![A-Za-z])" if name[1:].isalpha() else "") for name in _SYMBOLS)
)
_SUPERSCRIPTS = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _script(match: re.Match[str]) -> str:
    marker = match.group(1)
    body = match.group(2) if match.group(2) is not None else match.group(3)
    table = _SUPERSCRIPTS if marker == "^" else _SUBSCRIPTS
    if body and all(ord(char) in table for char in body):
        return body.translate(table)
    if marker == "^":
        return f"^{body}" if len(body) == 1 else f"^({body})"
    return f"_{body}"


def _convert_math(content: str) -> str | None:
    """Return plain text for a simple math span, or None when it uses unsupported LaTeX."""
    text = _SYMBOL_RE.sub(lambda match: _SYMBOLS[match.group(0)], content)
    while True:
        replaced = _TEXT_CMD.sub(r"\1", text)
        if replaced == text:
            break
        text = replaced
    if _COMMAND.search(text):
        return None
    text = _SCRIPT.sub(_script, text)
    text = re.sub(r"\{([^{}]*)\}", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _replace_math(match: re.Match[str]) -> str:
    content = match.group(1)
    if not any(marker in content for marker in ("\\", "^", "_")):
        return match.group(0)
    converted = _convert_math(content)
    return match.group(0) if converted is None else converted


def latex_to_plain(text: str) -> str:
    """Convert simple inline `$...$` LaTeX to plain text, leaving code and currency alone."""
    parts = _CODE_SPAN.split(text)
    for index in range(0, len(parts), 2):
        parts[index] = _MATH_SPAN.sub(_replace_math, parts[index])
    return "".join(parts)


def strip_meta(text: str) -> str:
    """Remove a leading 'Here is ... summary ...:' sentence and a trailing language note."""
    text = _LEADING_META.sub("", text, count=1)
    return _TRAILING_NOTE.sub("", text).strip()


def clean_summary(text: str) -> str:
    """Clean a summarize answer; only the summarize node applies this."""
    return latex_to_plain(strip_meta(text))
