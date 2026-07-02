"""Request-scoped gate for paid LLM providers (OpenAI).

OpenAI costs money, so only admin-initiated requests may use it. Every other
caller transparently falls back to the free providers (Groq / Gemini /
OpenRouter / Ollama).

The gate is a ``contextvars.ContextVar``: each request runs in its own asyncio
task / threadpool context, so ``set_allow_openai`` inside one request never
leaks into another. The default is ``False`` — fail safe (no OpenAI) for any
path that forgets to set it.

Set it as close to the LLM call as possible (same call stack), at the top of a
service/endpoint that knows whether the caller is admin. The two sinks that
read it are ``shared.groq_pool`` and ``services.cv_extractor``.
"""
from __future__ import annotations

import contextvars

_allow_openai: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "allow_openai", default=False
)


def set_allow_openai(allowed: bool) -> None:
    _allow_openai.set(bool(allowed))


def openai_allowed() -> bool:
    return _allow_openai.get()
