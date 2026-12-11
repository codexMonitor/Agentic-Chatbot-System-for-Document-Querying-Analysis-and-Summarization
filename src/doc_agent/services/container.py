import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TypeVar

from doc_agent.config import Settings
from doc_agent.services.base import Embedder, LLMService, VectorStore
from doc_agent.services.embeddings import EMBEDDERS
from doc_agent.services.limits import UsageLimiter
from doc_agent.services.llm import LLM_PROVIDERS
from doc_agent.services.vectorstore import (
    ChromaVectorStore,
    InMemoryVectorStore,
    SupabaseVectorStore,
)

T = TypeVar("T")


@dataclass
class Services:
    """Concrete provider-neutral services selected for one application configuration."""

    llm: LLMService
    store: VectorStore
    # Set only in demo mode.
    limiter: UsageLimiter | None = None


def _lookup(registry: dict[str, T], name: str, kind: str) -> T:
    entry = registry.get(name)
    if entry is None:
        known = ", ".join(sorted(registry))
        raise NotImplementedError(f"Unknown {kind} '{name}'. Known {kind}s: {known}.")
    return entry


def _make_llm(settings: Settings) -> LLMService:
    return _lookup(LLM_PROVIDERS, settings.llm_provider, "LLM provider")(settings)


def available_chat_providers(settings: Settings, unlocked: bool = False) -> list[dict[str, str]]:
    """List providers configured by the current environment and settings.

    `unlocked` says that a demo visitor entered the password; the demo lists only the owner's
    choice of provider unless the owner lets such visitors choose.
    """
    providers = []
    names = sorted(LLM_PROVIDERS, key=lambda name: (name != "gemini", name))
    for name in names:
        if name == "fake":
            if settings.llm_provider == "fake":
                providers.append({"provider": name, "model": ""})
        elif os.environ.get(f"{name.upper()}_API_KEY", "").strip():
            providers.append({"provider": name, "model": settings.chat_model(name)})
    if settings.demo_mode and not (unlocked and settings.demo_model_switch_enabled):
        # Demo visitors use the owner's choice, because it decides which account pays.
        return [item for item in providers if item["provider"] == settings.llm_provider]
    return providers


def select_chat_settings(
    settings: Settings, provider: str | None, model: str | None, unlocked: bool = False
) -> Settings:
    """Return settings for a requested provider/model after validating its configuration.

    In the demo, only an `unlocked` visitor may change the provider, and only if the owner allows
    it. The model name is always the owner's, because it decides the price.
    """
    selected = provider or settings.llm_provider
    if selected not in LLM_PROVIDERS:
        raise ValueError(f"Unknown provider '{selected}'.")
    if settings.demo_mode and (selected != settings.llm_provider or model is not None):
        may_switch = unlocked and settings.demo_model_switch_enabled and selected != "fake"
        if model is not None or not may_switch:
            raise ValueError("The model cannot be changed in the public demo.")
    key_name = None if selected == "fake" else f"{selected.upper()}_API_KEY"
    if key_name and not os.environ.get(key_name, "").strip():
        raise ValueError(f"{selected} provider not configured: {key_name} is missing.")
    if model is not None and not model.strip():
        raise ValueError("model must not be empty")
    changes = {"llm_provider": selected}
    if model is not None:
        changes["anthropic_model" if selected == "anthropic" else "llm_model"] = model
    elif selected == "gemini":
        changes["llm_model"] = settings.chat_model(selected)
    return replace(settings, **changes)


def _make_embedder(settings: Settings) -> Embedder:
    return _lookup(EMBEDDERS, settings.embedding_provider, "embedding provider")(settings)


def _make_chroma(settings: Settings) -> VectorStore:
    embedder_id = f"{settings.embedding_provider}:{settings.embedding_model}"
    return ChromaVectorStore(settings.persist_dir, _make_embedder(settings), embedder_id)


def _make_supabase(settings: Settings) -> VectorStore:
    embedder_id = f"{settings.embedding_provider}:{settings.embedding_model}"
    return SupabaseVectorStore(_make_embedder(settings), embedder_id)


VECTOR_STORES: dict[str, Callable[[Settings], VectorStore]] = {
    "memory": lambda settings: InMemoryVectorStore(),
    "chroma": _make_chroma,
    "supabase": _make_supabase,
}


def _make_store(settings: Settings) -> VectorStore:
    return _lookup(VECTOR_STORES, settings.vector_store, "vector store")(settings)


def build_services(settings: Settings) -> Services:
    """Construct the LLM and vector store selected by the settings."""
    return Services(
        llm=_make_llm(settings),
        store=_make_store(settings),
        limiter=UsageLimiter(settings) if settings.demo_mode else None,
    )
