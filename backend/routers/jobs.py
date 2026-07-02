import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Request

from models.schemas import JobDetail, JobItem, JobSearchResponse
from services import cv_store, engines
from services.chat_assistant import llm_rank_jobs
from services.freshness_engine import normalize_role, _role_alias_list
from services.job_search import get_job_detail, search_jobs
from services.opportunity_window import (
    _canon, build_cv_weights, score_jd_against_cv,
)
from shared.auth import get_current_user_optional, is_admin
from shared.db_session import get_db
from shared.llm_access import set_allow_openai
from shared.ratelimit import limiter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/jobs", tags=["jobs"])

# ─── Role → role_group pre-filter map ────────────────────────────────────────
# Maps canonical target_role values (user's self-declared role) to the
# role_group column values used in the JD DB table so we can pre-filter
# the pool to domain-relevant JDs before scoring.

_ROLE_TO_GROUPS: dict[str, list[str]] = {
    "backend":         ["web_application_development", "core_enterprise_systems_development"],
    "frontend":        ["web_application_development"],
    "fullstack":       ["web_application_development", "core_enterprise_systems_development"],
    "mobile":          ["mobile_application_development"],
    "devops":          ["devops_and_site_reliability_sre", "cloud_computing"],
    "data_engineer":   ["data_engineering"],
    "data_scientist":  ["data_science_and_ai_machine_learning", "data_analytics_and_business_intelligence"],
    "ai_engineer":     ["data_science_and_ai_machine_learning"],
    "ml_engineer":     ["data_science_and_ai_machine_learning"],
    "data":            ["data_science_and_ai_machine_learning", "data_engineering",
                        "data_analytics_and_business_intelligence"],
}


@router.get("/search", response_model=JobSearchResponse)
@limiter.limit("20/minute")
def job_search(
    request: Request,
    q: Optional[str] = Query(None),
    role_groups: Optional[List[str]] = Query(None),
    seniorities: Optional[List[str]] = Query(None),
    work_modes: Optional[List[str]] = Query(None),
    locations: Optional[List[str]] = Query(None),
    sources: Optional[List[str]] = Query(None),
    salary_min: Optional[int] = Query(None),
    days: Optional[int] = Query(None),
    sort: str = Query("newest"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    ai: bool = Query(False),
    user=Depends(get_current_user_optional),
    db=Depends(get_db),
):
    # Only admin may reach the paid OpenAI provider during LLM re-ranking.
    set_allow_openai(is_admin(user))

    # ── Tầng 1: Pool size ───────────────────────────────────────────────────
    # Pull a bigger domain-filtered pool then score + LLM re-rank before
    # paginating, so the best-matching JDs always surface on page 1.
    AI_STRUCTURED_POOL = 60   # JDs sent through structured scoring
    AI_LLM_TOP        = 15   # top-N from structured scoring sent to LLM

    cv = cv_store.get_latest_cv(db, user["user_id"]) if (ai and user) else None
    ai_applied = cv is not None

    search_kwargs = dict(
        db=db, q=q, role_groups=role_groups, seniorities=seniorities,
        work_modes=work_modes, locations=locations, sources=sources,
        salary_min=salary_min, days=days, sort=sort,
    )

    if ai_applied:
        extras     = cv.profile_extras or {}
        cv_seniority   = extras.get("seniority")         # e.g. "junior"
        cv_job_titles  = extras.get("past_job_titles") or []
        ontology       = engines.get_ontology()

        # ── Tầng 1: Domain pre-filter ───────────────────────────────────────
        # Narrow pool to JDs in the user's role_group(s) unless the caller
        # already supplied role_group filters (don't override explicit user choice).
        effective_role_groups = role_groups
        if not effective_role_groups and cv.target_role:
            effective_role_groups = _ROLE_TO_GROUPS.get(cv.target_role.lower())

        pool_items, _total_full, facets = search_jobs(
            **{**search_kwargs, "role_groups": effective_role_groups},
            page=1, page_size=AI_STRUCTURED_POOL,
        )

        # ── Tầng 2: Structured scoring (recency + seniority + domain) ───────
        cv_weights   = build_cv_weights(cv.skills_with_recency, ontology)
        cv_work_set  = {m.lower() for m in (cv.preferred_work_modes or [])}

        for item in pool_items:
            ev = score_jd_against_cv(
                jd_fields={
                    "skills_required":    item.get("skills_required") or [],
                    "skills_preferred":   item.get("skills_preferred") or [],
                    "skills_canonical":   item.get("skills") or [],
                    "min_exp":            item.get("min_exp"),
                    "max_exp":            item.get("max_exp"),
                    "location":           item.get("location"),
                    "work_mode":          item.get("work_mode"),
                    "seniority":          item.get("seniority"),
                    "title":              item.get("title"),
                    "description_summary": item.get("description_summary"),
                },
                cv_set=cv_weights,
                cv_years=cv.years_experience,
                cv_location=cv.preferred_location,
                cv_work_set=cv_work_set,
                ontology=ontology,
                cv_seniority=cv_seniority,
                cv_job_titles=cv_job_titles,
            )
            item.update({
                "match_score":             ev["match_score"],
                "skill_required_coverage": ev["skill_required_coverage"],
                "exp_fit":                 ev["exp_fit"],
                "location_match":          ev["location_match"],
                "work_mode_match":         ev["work_mode_match"],
                "matched_skills":          ev["matched_skills"],
                "missing_required":        ev["missing_required"],
                "missing_preferred":       ev["missing_preferred"],
                "blockers":                ev["blockers"],
                "llm_score":               ev["match_score"],  # default = structured score
                "match_summary":           "",
                "strengths":               [],
                "gaps":                    [],
            })

        # Sort by structured score → take top candidates for LLM
        pool_items.sort(
            key=lambda x: (x.get("match_score") or 0, x.get("posted_date") or ""),
            reverse=True,
        )

        # ── Tầng 3: LLM bổ sung LÝ DO KHỚP (top AI_LLM_TOP) — KHÔNG đổi điểm ─
        # match_score giữ nguyên = điểm WSM xác định (đã chứng minh độ bền bằng
        # sensitivity analysis, §3.6.1). LLM chỉ thêm match_summary/strengths/gaps
        # để giải thích ngữ cảnh; không trộn vào con số % để tránh một trọng số
        # blend không có cơ sở. Thứ hạng giữ theo điểm WSM (pool đã sort ở Tầng 2).
        top_for_llm  = pool_items[:AI_LLM_TOP]
        rest         = pool_items[AI_LLM_TOP:]
        top_ranked   = llm_rank_jobs(cv=cv, jobs=top_for_llm, max_jobs=AI_LLM_TOP)
        pool_items   = top_ranked + rest

        total  = len(pool_items)
        start  = (page - 1) * page_size
        items  = [JobItem(**it) for it in pool_items[start:start + page_size]]
    else:
        items_raw, total, facets = search_jobs(**search_kwargs, page=page, page_size=page_size)
        items = [JobItem(**it) for it in items_raw]

    return JobSearchResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        facets=facets,
        ai_applied=ai_applied,
    )

@router.get("/{jd_key}", response_model=JobDetail)
def job_detail(
    jd_key: str,
    ai: bool = Query(False),
    user=Depends(get_current_user_optional),
    db=Depends(get_db),
):
    detail = get_job_detail(db, jd_key)
    if not detail:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Job not found")

    if ai and user:
        user_id = user["user_id"]
        cv = cv_store.get_latest_cv(db, user_id)
        if cv:
            ontology       = engines.get_ontology()
            extras         = cv.profile_extras or {}
            cv_weights     = build_cv_weights(cv.skills_with_recency, ontology)
            cv_work_set    = {m.lower() for m in (cv.preferred_work_modes or [])}
            cv_seniority   = extras.get("seniority")
            cv_job_titles  = extras.get("past_job_titles") or []

            eval_result = score_jd_against_cv(
                jd_fields=detail,
                cv_set=cv_weights,
                cv_years=cv.years_experience,
                cv_location=cv.preferred_location,
                cv_work_set=cv_work_set,
                ontology=ontology,
                cv_seniority=cv_seniority,
                cv_job_titles=cv_job_titles,
            )
            detail.update({
                "match_score":      eval_result["match_score"],
                "matched_skills":   eval_result["matched_skills"],
                "missing_required": eval_result["missing_required"],
                "missing_preferred":eval_result["missing_preferred"],
                "blockers":         eval_result["blockers"],
            })

    return JobDetail(**detail)

from models.schemas import ChatRequest, ChatResponse

@router.post("/chat", response_model=ChatResponse)
@limiter.limit("10/minute")
def chat(request: Request, body: ChatRequest,
         user=Depends(get_current_user_optional), db=Depends(get_db)):
    from services.chat_assistant import chat as run_chat
    res = run_chat(db, body.message,
                   [t.model_dump() for t in body.history],
                   user_id=user["user_id"] if user else None,
                   context_type=body.context_type,
                   context_data=body.context_data)
    return ChatResponse(**res)
