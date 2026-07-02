"""CV Freshness / Health Score router (chuong3/3.2).

`/health-score` computes the Multi-criteria Freshness (8 dimensions) for the
authenticated user's stored CV and returns the per-dimension breakdown for the
radar chart. `/freshness-multi` is the same computation without persisting
history — used for live recompute previews.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from models.schemas import (
    HealthScoreResponse,
    MultiCriteriaResponse,
    SkillContributionItem,
)
from services import cv_store, engines
from shared.auth import get_current_user
from shared.db_session import get_db
from shared.ratelimit import limiter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/skills", tags=["freshness"])


@router.get("/health-score", response_model=HealthScoreResponse)
@limiter.limit("10/minute")
def health_score(request: Request, doc_id: str = "default", user=Depends(get_current_user), db=Depends(get_db)):
    user_id = user["user_id"]
    cv = cv_store.get_cv(db, user_id, doc_id)
    if cv is None:
        raise HTTPException(status_code=404, detail=f"No CV stored for user_id={user_id}")
    try:
        profile = engines.build_profile_from_cv(cv)
        result = engines.get_multi_engine().compute(db=db, profile=profile)
        engines.apply_llm_tips(user_id, profile, result)
    except Exception as e:
        logger.error("health-score failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    skill_res = result.skill_result
    return HealthScoreResponse(
        user_id=user_id,
        role=result.role,
        score=result.score,
        snapshot_date=result.snapshot_date.isoformat(),
        contributions=[
            SkillContributionItem(**c.__dict__)
            for c in (skill_res.contributions if skill_res else [])
        ],
        ideal_skills=skill_res.ideal_skills if skill_res else [],
        missing_ideal=skill_res.missing_ideal if skill_res else [],
        cold_start=result.cold_start,
        dimensions=[engines.dim_to_item(d) for d in result.dimensions],
        seniority=result.seniority,
    )


@router.get("/freshness-multi", response_model=MultiCriteriaResponse)
@limiter.limit("20/minute")
def freshness_multi(request: Request, doc_id: str = "default", user=Depends(get_current_user), db=Depends(get_db)):
    user_id = user["user_id"]
    cv = cv_store.get_cv(db, user_id, doc_id)
    if cv is None:
        raise HTTPException(status_code=404, detail=f"No CV stored for user_id={user_id}")
    try:
        profile = engines.build_profile_from_cv(cv)
        result = engines.get_multi_engine().compute(db=db, profile=profile)
        engines.apply_llm_tips(user_id, profile, result)
    except Exception as e:
        logger.error("freshness-multi failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    skill_res = result.skill_result
    return MultiCriteriaResponse(
        user_id=user_id,
        role=result.role,
        seniority=result.seniority,
        snapshot_date=result.snapshot_date.isoformat(),
        score=result.score,
        dimensions=[engines.dim_to_item(d) for d in result.dimensions],
        skill_contributions=[
            SkillContributionItem(**c.__dict__)
            for c in (skill_res.contributions if skill_res else [])
        ],
        ideal_skills=skill_res.ideal_skills if skill_res else [],
        missing_ideal=skill_res.missing_ideal if skill_res else [],
        cold_start=result.cold_start,
    )
