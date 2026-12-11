"""Deterministic language detection and answer-language pinning (no LLM call).

Only Vietnamese and English are supported targets. Detection is a heuristic: Vietnamese when the
text has enough Vietnamese-only letters or function words (see `detect_language`), else English.
`wrong_language` compares small function-word counts (English, Vietnamese, German, French,
Spanish) and flags an answer only when another language clearly dominates the pinned one.
"""

import re
import unicodedata

VIETNAMESE = "vi"
ENGLISH = "en"

INSTRUCTIONS = {
    ENGLISH: "Answer in English.",
    VIETNAMESE: "Trả lời bằng tiếng Việt.",
}
SUMMARY_INSTRUCTIONS = {
    ENGLISH: "Write the summary in English.",
    VIETNAMESE: "Viết bản tóm tắt bằng tiếng Việt.",
}

# Letters that occur in Vietnamese but not in German, French or Spanish.
_VI_LETTERS = set(
    "ăằắẳẵặầấẩẫậđềếểễệồốổỗộơờớởỡợưừứửữựạảẹẻẽịỉĩọỏụủũỳỵỷỹ"
    "ĂẰẮẲẴẶẦẤẨẪẬĐỀẾỂỄỆỒỐỔỖỘƠỜỚỞỠỢƯỪỨỬỮỰẠẢẸẺẼỊỈĨỌỎỤỦŨỲỴỶỸ"
)
_VI_WORDS = {
    "khong",
    "cua",
    "nhung",
    "cac",
    "duoc",
    "nao",
    "nguoi",
    "toi",
    "voi",
    "trong",
    "nhieu",
    "tom",
    "tat",
    "tai",
    "lieu",
    "nay",
    "gi",
    "mot",
    "sao",
    "lai",
    "quan",
    "la",
    "nhu",
}
# Accented function words are counted too, so short questions like "Scrum là gì?" qualify.
_VI_FUNCTION_WORDS = _VI_WORDS | {
    "là",
    "của",
    "và",
    "không",
    "gì",
    "những",
    "các",
    "tại",
    "như",
    "thế",
    "nào",
    "có",
    "được",
    "một",
    "nhiều",
    "bao",
    "nhiêu",
    "này",
    "với",
    "trong",
}
# One of these is enough in a short message: "xin chào" has no Vietnamese-only letter, because "à"
# is also French. None of them is a word in English, German, French or Spanish.
_VI_SHORT_WORDS = {"chào", "vâng", "không", "có", "gì", "nào", "tôi", "giúp"}
_SHORT_MESSAGE_WORDS = 4
# Greetings typed without accents, matched only as the whole message: "chao" alone is also Spanish
# and "cam on" could be part of an English sentence.
_VI_PLAIN_GREETINGS = {"xin chao", "chao ban", "xin chao ban", "cam on", "cam on ban"}
_WORDS = {
    "en": {
        "the",
        "and",
        "of",
        "is",
        "are",
        "that",
        "which",
        "with",
        "for",
        "this",
        "was",
        "were",
        "from",
        "by",
        "not",
        "it",
        "to",
    },
    "de": {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "nicht",
        "mit",
        "von",
        "für",
        "ein",
        "eine",
        "zu",
        "auf",
        "den",
        "dem",
        "auch",
        "sich",
        "wird",
        "werden",
        "im",
        "bei",
    },
    "fr": {
        "le",
        "les",
        "des",
        "est",
        "une",
        "du",
        "dans",
        "pour",
        "que",
        "qui",
        "avec",
        "sont",
        "pas",
        "sur",
        "au",
        "aux",
        "et",
    },
    "es": {
        "el",
        "los",
        "las",
        "una",
        "es",
        "por",
        "con",
        "para",
        "del",
        "su",
        "como",
        "más",
        "está",
        "y",
    },
}
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
_MIN_HITS = 3


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN.findall(text)]


def _has_vi_letter(token: str) -> bool:
    return any(char in _VI_LETTERS for char in token)


def detect_language(text: str) -> str:
    """Return "vi" for Vietnamese text and "en" otherwise, including empty text.

    Vietnamese needs either 25% of the words to be lowercase words with Vietnamese-only letters,
    two common Vietnamese function words, or a short message with one unmistakable word or that is
    an unaccented greeting. Capitalized words are skipped in the letter ratio so
    Vietnamese names inside an English sentence ("Who is Nguyễn Dũng?") stay English.
    """
    # Composed form, so a letter typed as a base plus a combining accent is still one letter.
    raw = _TOKEN.findall(unicodedata.normalize("NFC", text))
    if not raw:
        return ENGLISH
    accented = sum(token[0].islower() and _has_vi_letter(token) for token in raw)
    if accented / len(raw) >= 0.25:
        return VIETNAMESE
    if sum(token.lower() in _VI_FUNCTION_WORDS for token in raw) >= 2:
        return VIETNAMESE
    words = [token.lower() for token in raw]
    if len(words) <= _SHORT_MESSAGE_WORDS and not _VI_SHORT_WORDS.isdisjoint(words):
        return VIETNAMESE
    if " ".join(words) in _VI_PLAIN_GREETINGS:
        return VIETNAMESE
    return ENGLISH


def detect_document_language(text: str) -> str:
    """Like `detect_language`, for long text: Vietnamese only when it dominates the tokens.

    A single Vietnamese name inside an English document must not pin a Vietnamese summary.
    """
    tokens = _tokens(text)
    if not tokens:
        return ENGLISH
    hits = sum(_has_vi_letter(token) or token in _VI_WORDS for token in tokens)
    return VIETNAMESE if hits / len(tokens) >= 0.2 else ENGLISH


def answer_instruction(language: str) -> str:
    """The explicit last-line instruction that pins the answer language."""
    return INSTRUCTIONS[language]


def summary_instruction(language: str) -> str:
    """The instruction that pins the language of a summary."""
    return SUMMARY_INSTRUCTIONS[language]


def _scores(text: str) -> dict[str, int]:
    tokens = _tokens(text)
    scores = {lang: sum(token in words for token in tokens) for lang, words in _WORDS.items()}
    scores[VIETNAMESE] = sum(_has_vi_letter(token) or token in _VI_WORDS for token in tokens)
    return scores


def wrong_language(answer: str, pinned: str) -> bool:
    """True when another language clearly dominates the answer instead of the pinned one."""
    scores = _scores(answer)
    best = max(scores, key=lambda lang: scores[lang])
    return best != pinned and scores[best] >= _MIN_HITS and scores[best] >= 2 * scores[pinned]
