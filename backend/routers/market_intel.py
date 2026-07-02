"""Market Intelligence router.

Single endpoint returning KPIs + chart datasets for the /market-intel page in
one round-trip. All aggregations run in Postgres against jd_raw (no ChromaDB).
Public read-only data — no auth required.
"""
from fastapi import APIRouter, Depends, Query, Request

from services.market_intel import get_dashboard, get_cv_gap
from shared.db_session import get_db
from shared.auth import get_current_user
from shared.ratelimit import limiter

router = APIRouter(prefix="/api/skills", tags=["market-intel"])


@router.get("/market-intel/dashboard")
@limiter.limit("30/minute")
def market_intel_dashboard(
    request: Request,
    source: str = Query("all"),
    role_group: str | None = Query(None),
    seniority: str | None = Query(None),
    days: int | None = Query(None, ge=1, le=365),
    db=Depends(get_db),
):
    return get_dashboard(db, source=source, role_group=role_group, seniority=seniority, days=days)


@router.get("/market-intel/cv-gap")
@limiter.limit("10/minute")
def market_intel_cv_gap(
    request: Request,
    user=Depends(get_current_user),
    db=Depends(get_db)
):
    """Return the skill gap analysis for the logged-in user."""
    res = get_cv_gap(db, user["user_id"])
    if not res:
        return {"error": "No CV found"}
    return res
