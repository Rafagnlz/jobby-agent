"""Chat-model factory and the per-run LLM call budget.

The call budget is a simple circuit breaker: every node reads the running
``llm_calls`` counter from state, checks it against ``MAX_LLM_CALLS_PER_RUN``
before calling the model, and returns the incremented total. The graph runs
sequentially, so returning the cumulative total (not a delta) keeps the counter
correct.
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from job_scout.config import get_settings


class LLMBudgetExceededError(RuntimeError):
    """Raised when a run would exceed ``MAX_LLM_CALLS_PER_RUN``."""


def _export_provider_key(model: str) -> None:
    """Copy the provider's key from settings into the environment for LangChain.

    ``pydantic-settings`` reads ``.env`` into the ``Settings`` object but does not
    export to ``os.environ``, which is where the OpenAI and Groq clients look for their keys.
    """
    settings = get_settings()
    keys = {
        "openai:": ("OPENAI_API_KEY", settings.openai_api_key),
        "groq:": ("GROQ_API_KEY", settings.groq_api_key),
    }
    for prefix, (env_name, secret) in keys.items():
        if model.startswith(prefix) and not os.environ.get(env_name):
            key = secret.get_secret_value()
            if key:
                os.environ[env_name] = key


@lru_cache(maxsize=8)
def get_chat_model(model: str, temperature: float = 0.0) -> BaseChatModel:
    """Return a cached chat model for a LangChain provider string (e.g. ``openai:gpt-4o-mini``)."""
    _export_provider_key(model)
    return init_chat_model(model, temperature=temperature)


def structured_method(model: str) -> str:
    """How to ask ``model`` for structured output.

    Groq's open models break their tool-call JSON on long outputs ("Failed to parse
    tool call arguments as JSON" on every try with a full CV, Nov 3 2026). Groq's
    json_schema mode constrains the output to the schema, so it can't break.
    """
    return "json_schema" if model.startswith("groq:") else "function_calling"


def ensure_budget(current_calls: int, planned: int, max_calls: int) -> None:
    """Raise ``LLMBudgetExceededError`` if ``planned`` more calls would exceed ``max_calls``."""
    if current_calls + planned > max_calls:
        raise LLMBudgetExceededError(
            f"Run would make {current_calls + planned} LLM calls, exceeding MAX_LLM_CALLS_PER_RUN={max_calls}."
        )
