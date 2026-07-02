"""Shared Groq API pool — used by chat_assistant, advisor, and cv_extractor.

All Groq calls must go through ``groq_post()`` so the rate-limit tracking and
key-rotation logic is applied **globally** (not per-service).  Previously each
service had its own ``requests.post(GROQ_URL, ...)`` call, which meant the
30 req/min limit was shared but not coordinated — any burst from one service
immediately starved the others.

Key rotation:
  Set CHAT_GROQ_API_KEY, CHAT_GROQ_API_KEY_2 ... CHAT_GROQ_API_KEY_5 in .env.
  Each extra key adds another 30 req/min to the global budget.
  Keys are chosen round-robin, preferring the one with the fewest recent calls.

Rate limiting:
  Each key slot allows max 25 req/min (5 below Groq's hard 30 limit as buffer).
  If ALL keys are saturated the call either waits briefly or returns None.

Retry:
  On HTTP 429 the offending key is marked cooling (using retry-after header),
  and the call retries on the next available key with exponential backoff.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from typing import Optional

import requests

from shared.llm_access import openai_allowed

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TIMEOUT_SEC = 15.0

_GROQ_MAX_RPM = 25        # per-key budget (Groq hard-limit = 30, keep 5 buffer)
_MAX_WAIT_SEC = 12        # give up if all keys throttled longer than this

_pool_lock = threading.Lock()


# ─── Key slot ─────────────────────────────────────────────────────────────────

class _KeySlot:
    """Rate-limit state for one API key."""

    def __init__(self, key: str, provider: str = "groq") -> None:
        self.key = key
        self.provider = provider
        if provider == "openrouter":
            self.max_rpm = 15
        elif provider == "openai":
            self.max_rpm = 50
        elif provider == "gemini":
            self.max_rpm = 15
        else:
            self.max_rpm = _GROQ_MAX_RPM
        self._times: deque[float] = deque()
        self.throttled_until: float = 0.0

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        return time.monotonic() >= self.throttled_until

    def wait_seconds(self) -> float:
        return max(0.0, self.throttled_until - time.monotonic())

    def record_call(self) -> None:
        now = time.monotonic()
        self._times.append(now)
        cutoff = now - 60
        while self._times and self._times[0] < cutoff:
            self._times.popleft()

    def calls_last_minute(self) -> int:
        cutoff = time.monotonic() - 60
        return sum(1 for t in self._times if t >= cutoff)

    def mark_throttled(self, retry_after: int = 60) -> None:
        self.throttled_until = time.monotonic() + retry_after
        logger.warning(
            "groq_pool: key …%s throttled for %ds", self.key[-6:], retry_after
        )


# ─── Pool ─────────────────────────────────────────────────────────────────────

_slots: list[_KeySlot] = []


def _reload_pool() -> None:
    """Scan env for CHAT_GROQ_API_KEY[_2…_5] and rebuild the slot list."""
    global _slots
    keys: list[str] = []
    primary = os.getenv("CHAT_GROQ_API_KEY", "")
    if primary:
        keys.append(primary)
    for i in range(2, 6):
        k = os.getenv(f"CHAT_GROQ_API_KEY_{i}", "")
        if k and k not in keys:
            keys.append(k)
    _slots = [_KeySlot(k, provider="groq") for k in keys]
    
    or_key = os.getenv("OPENROUTER_API_KEY", "")
    if or_key:
        _slots.append(_KeySlot(or_key, provider="openrouter"))

    oa_key = os.getenv("OPENAI_API_KEY", "")
    if oa_key:
        _slots.append(_KeySlot(oa_key, provider="openai"))

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key:
        _slots.append(_KeySlot(gemini_key, provider="gemini"))

    if _slots:
        logger.info("groq_pool: loaded %d key(s) (including external providers if any)", len(_slots))
    else:
        logger.warning("groq_pool: no API keys found in env")


def _pick_slot() -> Optional[_KeySlot]:
    """Return an available slot. OpenAI is paid, so it is only eligible for
    admin requests (see shared.llm_access); everyone else uses the free
    providers. When allowed, OpenAI is preferred, else fewest recent calls."""
    allow_oa = openai_allowed()
    available = [
        s for s in _slots
        if s.is_available() and s.calls_last_minute() < s.max_rpm
        and (allow_oa or s.provider != "openai")
    ]
    if not available:
        return None

    # Prefer OpenAI when the caller is allowed to use it
    if allow_oa:
        for s in available:
            if s.provider == "openai":
                return s

    return min(available, key=lambda s: s.calls_last_minute())


# ─── Public API ───────────────────────────────────────────────────────────────

def groq_post(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    response_format: Optional[dict] = None,
    timeout: float = GROQ_TIMEOUT_SEC,
    stream: bool = False,
) -> Optional[dict]:
    """Send a chat-completion request to Groq with rotation + retry.

    Returns the parsed JSON response dict, or ``None`` on failure.
    Always falls back gracefully — never raises.
    """
    with _pool_lock:
        if not _slots:
            _reload_pool()

    if not _slots:
        return None

    max_retry = max(3, len(_slots) + 1)
    for attempt in range(max_retry):
        with _pool_lock:
            slot = _pick_slot()
            if slot is None:
                # All keys saturated — find minimum wait
                min_wait = min((s.wait_seconds() for s in _slots), default=5.0)

        if slot is None:
            if min_wait > _MAX_WAIT_SEC:
                logger.warning("groq_pool: all keys throttled (>%ds), giving up", _MAX_WAIT_SEC)
                return None
            logger.info("groq_pool: all keys busy, waiting %.1fs", min_wait)
            time.sleep(min_wait + 0.1)
            with _pool_lock:
                slot = _pick_slot()
            if slot is None:
                return None

        is_or = (slot.provider == "openrouter")
        is_oa = (slot.provider == "openai")
        is_gemini = (slot.provider == "gemini")
        
        if is_or:
            url = "https://openrouter.ai/api/v1/chat/completions"
            actual_model = "meta-llama/llama-3.3-70b-instruct:free"
        elif is_oa:
            url = "https://api.openai.com/v1/chat/completions"
            actual_model = "gpt-4o-mini"
        elif is_gemini:
            url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            actual_model = "gemini-2.0-flash"
        else:
            url = GROQ_URL
            # 70b > 8b ở khả năng trích bộ lọc / hiểu ngôn ngữ (vẫn free trên Groq).
            actual_model = os.getenv("CHAT_GROQ_MODEL", "llama-3.3-70b-versatile")
        
        payload: dict = {
            "model": actual_model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {slot.key}",
            "Content-Type": "application/json",
        }
        if is_or:
            headers["HTTP-Referer"] = "http://localhost:5173"
            headers["X-Title"] = "CV Assistant MVP"

        try:
            with _pool_lock:
                slot.record_call()
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)

            if r.status_code == 429:
                retry_after = int(r.headers.get("retry-after", 60))
                with _pool_lock:
                    slot.mark_throttled(retry_after)
                backoff = min(2 ** attempt, 8)
                logger.info("groq_pool: 429 on key …%s, retrying in %ds", slot.key[-6:], backoff)
                time.sleep(backoff)
                continue  # try next key

            r.raise_for_status()
            content = (
                r.json().get("choices", [{}])[0]
                 .get("message", {})
                 .get("content", "")
            )
            if not content:
                return None
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                logger.warning("groq_pool: JSON parse error in response")
                return None

        except requests.exceptions.HTTPError as e:
            logger.warning("groq_pool: HTTP error: %s", e)
            return None
        except Exception as e:
            logger.warning("groq_pool: unexpected error: %s", e)
            return None

    logger.warning("groq_pool: exhausted %d attempts", max_retry)
    return None


def is_available() -> bool:
    """True if at least one key is configured and CHAT_USE_GROQ=true."""
    enabled = os.getenv("CHAT_USE_GROQ", "false").lower() in ("true", "1", "yes")
    return enabled and bool(os.getenv("CHAT_GROQ_API_KEY"))
