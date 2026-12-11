import os
import re
from collections.abc import Callable
from typing import Any

from langsmith import traceable

from doc_agent.config import Settings
from doc_agent.services._gemini import make_gemini_client
from doc_agent.services.base import LLMService
from doc_agent.services.errors import (
    LLMError,
    ProviderAccessError,
    call_with_retry,
    mask_secrets,
    request_remaining_s,
)
from doc_agent.services.usage import record_llm_usage

# Output cap per Anthropic call; model thinking counts towards it. Gemini calls set no cap.
ANTHROPIC_MAX_TOKENS = 8192

_TASK_RE = re.compile(r"### TASK: (\w+)")
_SUMMARIZE_HINTS = ("summar", "tl;dr", "overview")
_ANALYSIS_HINTS = ("analy", "compare", "extract", "key points", "pros and cons")
_CHAT_PATTERNS = (
    r"(?:hello|hi|hey|good (?:morning|afternoon|evening)|xin chào|chào)"
    r"(?: (?:there|everyone|bạn|anh|chị))?",
    r"(?:thanks|thank you|many thanks)"
    r"(?: (?:very much|so much|a lot|for (?:your|the) (?:help|assistance)))?",
    r"cảm ơn(?: (?:bạn|anh|chị|rất|nhiều|lắm))*",
    r"(?:great|good|okay|ok|got it|understood|được rồi|đã hiểu)"
    r"(?: (?:that|this) (?:helps|helped|is helpful|s helpful))?",
    r"(?:that|this) (?:helps|helped|is helpful|s helpful)",
    r"(?:who are you|what can you do|how can you help|bạn có thể làm gì)",
    r"how (?:do|can|should) i (?:use|open|start|upload|add|ask)"
    r"(?: (?:a |an |the |my |this |your )?"
    r"(?:document|file|assistant|chatbot|app|application|system|conversation|question))?"
    r"(?: to (?:the |this )?(?:assistant|chatbot|app|application|system))?",
)


def _is_chat_question(question: str) -> bool:
    normalized = " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split())
    return any(re.fullmatch(pattern, normalized) for pattern in _CHAT_PATTERNS)


def _trace_inputs(inputs: dict) -> dict:
    prompt = str(inputs.get("prompt", ""))
    return {"messages": [{"role": "user", "content": mask_secrets(prompt)}]}


def _usage_metadata(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None

    names = {
        "input_tokens": ("input_tokens", "prompt_token_count", "prompt_tokens"),
        "output_tokens": ("output_tokens", "candidates_token_count", "completion_tokens"),
        "total_tokens": ("total_tokens", "total_token_count"),
    }
    counts: dict[str, int] = {}
    for target, candidates in names.items():
        for name in candidates:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                counts[target] = value
                break
    return counts or None


def _token_count(usage: Any, name: str) -> int | None:
    """Read an optional token count from SDK usage (object or dict); None when not reported."""
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _trace_chat_output(response: Any) -> dict:
    text = getattr(response, "text", None) or ""
    output = {"messages": [{"role": "assistant", "content": mask_secrets(text)}]}
    usage = _usage_metadata(response)
    if usage is not None:
        output["usage_metadata"] = usage
    return output


def _raise_access_error(error: Exception, provider: str) -> None:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status in (401, 403):
        raise ProviderAccessError(
            f"{provider} authentication failed. Check its key or switch to another provider."
        ) from error
    if status == 402 or (status == 400 and "credit balance" in str(error).lower()):
        raise ProviderAccessError(
            f"{provider} credit is unavailable. Check billing or switch to another provider."
        ) from error


class FakeLLM:
    """Deterministic offline LLM driven by the `### TASK: <name>` header."""

    def invoke(self, prompt: str) -> str:
        """Return the deterministic fake response and report its synthetic usage counts."""
        header, _, payload = prompt.partition("\n---\n")
        match = _TASK_RE.search(header)
        task = match.group(1) if match else "unknown"
        if task == "route":
            text = payload.lower()
            if _is_chat_question(payload):
                answer = "chat"
            elif any(hint in text for hint in _SUMMARIZE_HINTS):
                answer = "summarize"
            elif any(hint in text for hint in _ANALYSIS_HINTS):
                answer = "analysis"
            else:
                answer = "qa"
        elif task == "chat":
            if not _is_chat_question(payload):
                answer = "I can only help with your uploaded documents."
            else:
                answer = (
                    "I can answer questions about, analyze, and summarize uploaded documents "
                    "with citations."
                )
        elif task == "rewrite":
            answer = payload.rpartition("New question:")[2].strip()
        else:
            answer = f"[fake-llm:{task}] " + " ".join(payload.split())[:200]
        record_llm_usage(len(prompt.split()), len(answer.split()))
        return answer


class GeminiLLM:
    """Google Gemini (AI Studio) chat model. The key is read from GEMINI_API_KEY."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if not settings.llm_model:
            raise LLMError("DOC_AGENT_LLM_MODEL is not set: choose a Gemini model name.")
        self._model = settings.llm_model
        self._max_retries = settings.llm_max_retries
        self._timeout_s = settings.llm_timeout_s
        self._client = client if client is not None else make_gemini_client(settings)
        self._traced_generate_content = traceable(
            self._generate_content,
            run_type="llm",
            name="Gemini chat",
            metadata={"ls_provider": "google_genai", "ls_model_name": self._model},
            process_inputs=_trace_inputs,
            process_outputs=_trace_chat_output,
            exceptions_to_handle=(LLMError,),
        )

    def invoke(self, prompt: str) -> str:
        """Generate text with Gemini and record token counts reported by the response."""
        response = self._traced_generate_content(prompt)
        usage = _usage_metadata(response) or {}
        # Gemini counts thoughts separately: they are not part of output_tokens.
        thinking = _token_count(getattr(response, "usage_metadata", None), "thoughts_token_count")
        record_llm_usage(usage.get("input_tokens"), usage.get("output_tokens"), thinking)
        text = getattr(response, "text", None)
        if not text:
            raise LLMError(f"Gemini model '{self._model}' returned an empty response.")
        return text

    def _generate_content(self, prompt: str) -> Any:
        def generate() -> Any:
            try:
                remaining_s = request_remaining_s()
                if remaining_s is None:
                    return self._client.models.generate_content(model=self._model, contents=prompt)

                from google.genai import types

                timeout_ms = max(1, int(min(self._timeout_s, remaining_s) * 1000))
                config = types.GenerateContentConfig(
                    http_options=types.HttpOptions(timeout=timeout_ms)
                )
                return self._client.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
            except Exception as error:
                _raise_access_error(error, "Gemini")
                raise

        return call_with_retry(
            generate,
            max_retries=self._max_retries,
            what=f"Gemini model '{self._model}'",
        )


class AnthropicLLM:
    """Anthropic Messages API with the shared provider retry layer."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if not settings.anthropic_model:
            raise LLMError("DOC_AGENT_ANTHROPIC_MODEL is not set.")
        if client is None:
            key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not key:
                raise LLMError("Anthropic provider not configured: ANTHROPIC_API_KEY is missing.")
            from anthropic import Anthropic

            client = Anthropic(api_key=key, timeout=settings.llm_timeout_s, max_retries=0)
        self._client = client
        self._model = settings.anthropic_model
        self._timeout_s = settings.llm_timeout_s
        self._max_retries = settings.llm_max_retries
        self._traced_generate = traceable(
            self._generate,
            run_type="llm",
            name="Anthropic chat",
            metadata={"ls_provider": "anthropic", "ls_model_name": self._model},
            process_inputs=_trace_inputs,
            process_outputs=self._trace_output,
            exceptions_to_handle=(LLMError,),
        )

    @staticmethod
    def _text(response: Any) -> str:
        return "".join(block.text for block in response.content if block.type == "text")

    @classmethod
    def _trace_output(cls, response: Any) -> dict:
        output = {"messages": [{"role": "assistant", "content": mask_secrets(cls._text(response))}]}
        usage = getattr(response, "usage", None)
        if usage is not None:
            output["usage_metadata"] = {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            }
        return output

    def invoke(self, prompt: str) -> str:
        """Generate text with Anthropic and record response usage when present."""
        response = self._traced_generate(prompt)
        usage = getattr(response, "usage", None)
        record_llm_usage(
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
            # Anthropic already includes thinking in output_tokens.
            _token_count(getattr(usage, "output_tokens_details", None), "thinking_tokens"),
        )
        text = self._text(response)
        if not text:
            raise LLMError(f"Anthropic model '{self._model}' returned an empty response.")
        return text

    def _generate(self, prompt: str) -> Any:
        def generate() -> Any:
            remaining = request_remaining_s()
            timeout = self._timeout_s if remaining is None else min(self._timeout_s, remaining)
            try:
                return self._client.messages.create(
                    model=self._model,
                    max_tokens=ANTHROPIC_MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=max(0.001, timeout),
                )
            except Exception as error:
                _raise_access_error(error, "Anthropic")
                raise

        return call_with_retry(
            generate, max_retries=self._max_retries, what=f"Anthropic model '{self._model}'"
        )


LLM_PROVIDERS: dict[str, Callable[[Settings], LLMService]] = {
    "fake": lambda settings: FakeLLM(),
    "gemini": GeminiLLM,
    "anthropic": AnthropicLLM,
}
