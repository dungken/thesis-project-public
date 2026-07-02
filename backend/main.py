"""CV Assistant MVP — FastAPI modulith entrypoint.

One service mounting feature routers, instead of the original 4-microservice
fan-out. Designed to fit Render's free 512MB tier: no embedding model, no
ChromaDB, no NER service — skill matching uses the in-process ontology and CV
extraction is delegated to Groq.
"""
import logging
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from config import settings
from routers import auth, cv, freshness, market_intel, opportunity, jobs, admin
from shared.db_session import init_db
from shared.ratelimit import limiter

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(settings.service_name)

# Optional Sentry — only wired up if a DSN is configured.
_sentry_dsn = os.getenv("SENTRY_DSN")
if _sentry_dsn:
    import sentry_sdk

    sentry_sdk.init(dsn=_sentry_dsn, traces_sample_rate=0.1)

app = FastAPI(title="CV Assistant MVP", version="1.0.0")

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(cv.router)
app.include_router(freshness.router)
app.include_router(opportunity.router)
app.include_router(market_intel.router)
app.include_router(jobs.router)
app.include_router(admin.router)


@app.on_event("startup")
def _startup():
    init_db()
    logger.info("CV Assistant MVP started — CORS origins: %s", settings.cors_origins)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": settings.service_name}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=settings.port)
