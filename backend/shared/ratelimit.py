"""Shared slowapi limiter, keyed by client IP.

Defined in its own module so both `main.py` (to register the handler) and the
routers (to apply `@limiter.limit(...)`) import the same instance.
"""
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
