"""Shared singletons + helpers for the freshness/opportunity routers.

Extracted from the original skill_service `main.py` so the routers stay thin.
The ontology and the freshness engines are stateless after construction, so we
build each once and reuse it across requests.
"""
import logging
from dataclasses import asdict as _dataclass_asdict

from models.schemas import DimensionScoreItem
from services.freshness_engine import (
    CVFreshnessEngine,
    CVProfileInput,
    CVSkillInput,
    MultiCriteriaFreshnessEngine,
    normalize_role,
)
from services.ontology import SkillOntology
from shared.db_session import SessionLocal
from services import cv_store

logger = logging.getLogger(__name__)

_ontology: SkillOntology | None = None
_freshness_engine: CVFreshnessEngine | None = None
_multi_engine: MultiCriteriaFreshnessEngine | None = None


def get_ontology() -> SkillOntology:
    global _ontology
    if _ontology is None:
        _ontology = SkillOntology()
    return _ontology


def get_freshness_engine() -> CVFreshnessEngine:
    global _freshness_engine
    if _freshness_engine is None:
        _freshness_engine = CVFreshnessEngine(get_ontology())
    return _freshness_engine


def get_multi_engine() -> MultiCriteriaFreshnessEngine:
    """Singleton MultiCriteriaFreshnessEngine — 8 dimensions (chuong3/3.2)."""
    global _multi_engine
    if _multi_engine is None:
        _multi_engine = MultiCriteriaFreshnessEngine(get_ontology(), get_freshness_engine())
    return _multi_engine


def dim_to_item(d) -> DimensionScoreItem:
    """Flatten the engine's nested DimensionScore dataclass for Pydantic."""
    return DimensionScoreItem(**_dataclass_asdict(d))


def build_profile_from_cv(cv) -> CVProfileInput:
    """Build CVProfileInput from a stored CVRecord (cv_store)."""
    extras = cv.profile_extras or {}
    return CVProfileInput(
        skills=[
            CVSkillInput(name=s["name"], last_used_year=s.get("last_used_year"))
            for s in cv.skills_with_recency
        ],
        # CV lưu target_role dạng free-text ("Fresher Backend Developer") —
        # chuẩn hoá về canonical để khớp skill_trends + ontology (nếu không
        # cả chiều Skill lẫn Market Alignment sẽ bị 0 + báo cold-start giả).
        role=normalize_role(cv.target_role),
        seniority=extras.get("seniority") or "junior",
        years_experience=cv.years_experience,
        past_job_titles=list(extras.get("past_job_titles") or []),
        num_projects=int(extras.get("num_projects") or 0),
        project_skill_counts=list(extras.get("project_skill_counts") or []),
        degree=extras.get("degree"),
        major=extras.get("major"),
        achievement_text=extras.get("achievement_text") or "",
        language_text=extras.get("language_text") or "",
        has_contact=bool(extras.get("has_contact", True)),
        has_summary=bool(extras.get("has_summary", False)),
        has_education=bool(extras.get("has_education", False)),
        has_experience=bool(extras.get("has_experience", False)),
        has_skills=bool(extras.get("has_skills", True)),
        has_projects=bool(extras.get("has_projects", False)),
    )


def apply_llm_tips(user_id: str, profile: CVProfileInput, result) -> None:
    """In-place: replace rule-based tips with LLM tips when Groq is available.
    Silently no-ops if Groq is disabled or fails. Breakdown stays rule-based."""
    try:
        from services.advisor import enrich_tips

        skill_res = result.skill_result
        top_contribs = []
        if skill_res and skill_res.contributions:
            top_contribs = [
                c.skill
                for c in sorted(
                    skill_res.contributions, key=lambda c: c.contribution, reverse=True
                )[:5]
            ]
        llm_tips = enrich_tips(
            user_id=user_id,
            role=result.role,
            seniority=result.seniority or "junior",
            snapshot_date=result.snapshot_date.isoformat(),
            cv_skills=[s.name for s in profile.skills],
            dimensions=result.dimensions,
            missing_top_market=(skill_res.missing_ideal if skill_res else None),
            top_contributors=top_contribs,
        )
        if not llm_tips:
            return
        for dim in result.dimensions:
            new_tips = llm_tips.get(dim.name)
            if new_tips and dim.detail:
                dim.detail.tips = new_tips
    except Exception as e:
        logger.warning("LLM tips enrich failed (keeping rule-based): %s", e)


def recompute_freshness_bg(user_id: str, doc_id: str = cv_store.DEFAULT_DOC_ID) -> None:
    """Background job: recompute Multi-criteria Freshness for `(user_id, doc_id)`.
    Opens its own DB session since the request session is already closed."""
    db = SessionLocal()
    try:
        cv = cv_store.get_cv(db, user_id, doc_id)
        if cv is None:
            logger.warning("BG recompute: no CV for user_id=%s doc_id=%s", user_id, doc_id)
            return
        profile = build_profile_from_cv(cv)
        multi_result = get_multi_engine().compute(db=db, profile=profile)
        logger.info(
            "BG recompute done user=%s role=%s total=%.2f cold_start=%s",
            user_id, cv.target_role, multi_result.score, multi_result.cold_start,
        )
    except Exception as e:
        logger.error("BG recompute failed for user=%s: %s", user_id, e, exc_info=True)
    finally:
        db.close()
