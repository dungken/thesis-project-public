"""Opportunity Window router (§FR-D1).

Returns recent JDs that match the authenticated user's CV, plus per-JD
application status tracking (saved/applied/interview/rejected).
"""
import logging
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func

from models.database import UserJdStatusDB
from models.schemas import OpportunityJDItem, OpportunityWindowResponse
from services import cv_store, engines
from services.freshness_engine import normalize_role
from services.opportunity_window import find_opportunities
from shared.auth import get_current_user
from shared.db_session import get_db
from shared.ratelimit import limiter
    
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/skills", tags=["opportunity"])


def _bulk_get_jd_statuses(db, user_id: str, doc_id: str, jd_keys: list[str]) -> dict[str, str]:
    if not jd_keys:
        return {}
    rows = (
        db.query(UserJdStatusDB)
        .filter(
            UserJdStatusDB.user_id == user_id,
            UserJdStatusDB.doc_id == doc_id,
            UserJdStatusDB.jd_key.in_(jd_keys),
        )
        .all()
    )
    return {r.jd_key: r.status for r in rows}


@router.get("/opportunity-window", response_model=OpportunityWindowResponse)
@limiter.limit("20/minute")
def opportunity_window(
    request: Request,
    days: int = Query(30, ge=1, le=180),
    limit: int = Query(20, ge=1, le=100),
    min_match: float = Query(0.4, ge=0.0, le=1.0),
    work_modes: Optional[List[str]] = Query(None),
    sort: str = Query("match", regex="^(match|newest|salary)$"),
    doc_id: str = Query("default"),
    user=Depends(get_current_user),
    db=Depends(get_db),
):
    user_id = user["user_id"]
    cv = cv_store.get_cv(db, user_id, doc_id)
    if cv is None:
        raise HTTPException(status_code=404, detail=f"No CV stored for user_id={user_id}")
    skill_names = [s["name"] for s in cv.skills_with_recency]
    role = normalize_role(cv.target_role)  # free-text title → canonical role
    effective_modes = work_modes if work_modes is not None else (cv.preferred_work_modes or None)
    opps, aggregate = find_opportunities(
        db=db, cv_skills=skill_names, target_role=role,
        cv_years=cv.years_experience,
        cv_location=cv.preferred_location,
        cv_work_modes=effective_modes,
        days=days, limit=limit, min_match=min_match,
        ontology=engines.get_ontology(),
    )

    if sort == "newest":
        opps.sort(key=lambda o: o.posted_date, reverse=True)
    elif sort == "salary":
        opps.sort(key=lambda o: (o.salary_max or o.salary_min or 0), reverse=True)

    jd_keys = [o.jd_key for o in opps]
    status_map = _bulk_get_jd_statuses(db, user_id, doc_id, jd_keys) if jd_keys else {}

    items = []
    for o in opps:
        d = dict(o.__dict__)
        d["status"] = status_map.get(o.jd_key, "new")
        items.append(OpportunityJDItem(**d))

    return OpportunityWindowResponse(
        user_id=user_id, role=role, days=days,
        items=items, aggregate=aggregate,
    )


@router.put("/jd-status")
@limiter.limit("30/minute")
def upsert_jd_status(
    request: Request,
    jd_key: str = Query(...),
    status: str = Query(..., regex="^(new|saved|applied|interview|rejected)$"),
    doc_id: str = Query("default"),
    user=Depends(get_current_user),
    db=Depends(get_db),
):
    user_id = user["user_id"]
    row = (
        db.query(UserJdStatusDB)
        .filter(
            UserJdStatusDB.user_id == user_id,
            UserJdStatusDB.doc_id == doc_id,
            UserJdStatusDB.jd_key == jd_key,
        )
        .one_or_none()
    )
    if status == "new":
        if row:
            db.delete(row)
            db.commit()
        return {"status": "new", "jd_key": jd_key}
    if row:
        row.status = status
        row.updated_at = datetime.utcnow()
    else:
        row = UserJdStatusDB(user_id=user_id, doc_id=doc_id, jd_key=jd_key, status=status, updated_at=datetime.utcnow())
        db.add(row)
    db.commit()
    return {"status": status, "jd_key": jd_key}


@router.get("/jd-status/stats")
def jd_status_stats(doc_id: str = "default", user=Depends(get_current_user), db=Depends(get_db)):
    rows = (
        db.query(UserJdStatusDB.status, func.count(UserJdStatusDB.id))
        .filter(UserJdStatusDB.user_id == user["user_id"], UserJdStatusDB.doc_id == doc_id)
        .group_by(UserJdStatusDB.status)
        .all()
    )
    return {"counts": {status: cnt for status, cnt in rows}}
