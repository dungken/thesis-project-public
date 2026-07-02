"""Admin router for the skill-learning loop.

Workflow:
  POST /api/admin/extract-batch?n=20&lang=vi   pull JDs, extract+verify, stage
  POST /api/admin/auto-gate                     funnel: auto-accept/gray/reject
  GET  /api/admin/candidates?decision=gray      human review queue (by freq)
  POST /api/admin/candidates/{id}/approve       promote → ontology + alias
  POST /api/admin/candidates/{id}/reject
  GET  /api/admin/ontology / extractions / stats

NOTE: no auth guard yet — intended for local/admin use. Protect before exposing.
"""
from fastapi import APIRouter, Depends, Query, Body
from sqlalchemy import text

from models.database import (
    SkillOntologyDB, SkillAliasDB, SkillCandidateDB, SkillJdExtractionDB,
    UserDB, UserCVDB
)
from services.skill_pipeline import run_extract_batch
from services.skill_gate import auto_gate, promote, reject
from services.jd_cleaner import get_quality_stats, preview_clean_batch, approve_clean_batch, evaluate_and_save, update_jd_field
from shared.db_session import get_db
from shared.auth import require_admin

router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.post("/extract-batch")
def extract_batch(n: int = Query(20, ge=1, le=200), lang: str = Query("any"), db=Depends(get_db)):
    """Pull N JDs from jd_raw, extract + verify + normalize, stage candidates."""
    return run_extract_batch(db, n=n, lang=lang)


@router.post("/auto-gate")
def run_auto_gate(
    auto_freq: int = Query(3, ge=1), auto_consistency: float = Query(0.8, ge=0, le=1),
    gray_freq: int = Query(2, ge=1), db=Depends(get_db),
):
    """Run the funnel over pending candidates."""
    return auto_gate(db, auto_freq=auto_freq, auto_consistency=auto_consistency, gray_freq=gray_freq)


@router.get("/candidates")
def list_candidates(
    decision: str | None = Query(None), limit: int = Query(50, le=500),
    sort: str = Query("recent"), db=Depends(get_db),
):
    from datetime import datetime, timedelta
    q = db.query(SkillCandidateDB)
    if decision:
        q = q.filter(SkillCandidateDB.decision == decision)
    primary = SkillCandidateDB.updated_at.desc() if sort == "recent" else SkillCandidateDB.freq.desc()
    rows = q.order_by(primary, SkillCandidateDB.freq.desc()).limit(limit).all()
    cutoff = datetime.utcnow() - timedelta(minutes=15)
    return [{
        "id": r.id, "surface": r.surface, "proposed_canonical": r.proposed_canonical,
        "type": r.proposed_type, "lang": r.lang, "freq": r.freq,
        "consistency": round(r.consistency or 0, 2), "score": r.score,
        "decision": r.decision, "votes": r.canonical_votes, "evidence": r.example_evidence,
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        "recent": bool(r.updated_at and r.updated_at >= cutoff),
    } for r in rows]


@router.post("/candidates/{cid}/approve")
def approve_candidate(cid: int, db=Depends(get_db)):
    return promote(db, cid, approver="human")


@router.post("/candidates/{cid}/reject")
def reject_candidate(cid: int, db=Depends(get_db)):
    return reject(db, cid)


@router.get("/ontology")
def list_ontology(status: str | None = Query(None), limit: int = Query(100, le=1000), db=Depends(get_db)):
    q = db.query(SkillOntologyDB)
    if status:
        q = q.filter(SkillOntologyDB.status == status)
    rows = q.order_by(SkillOntologyDB.created_at.desc()).limit(limit).all()
    return {
        "total": db.query(SkillOntologyDB).count(),
        "learned": db.query(SkillOntologyDB).filter(SkillOntologyDB.status == "learned").count(),
        "aliases": db.query(SkillAliasDB).count(),
        "aliases_learned": db.query(SkillAliasDB).filter(SkillAliasDB.status == "learned").count(),
        "items": [{"canonical": r.canonical, "type": r.skill_type, "status": r.status} for r in rows],
    }


@router.get("/extractions")
def list_extractions(jd_key: str | None = Query(None), limit: int = Query(100, le=1000), db=Depends(get_db)):
    q = db.query(SkillJdExtractionDB)
    if jd_key:
        q = q.filter(SkillJdExtractionDB.jd_key == jd_key)
    rows = q.order_by(SkillJdExtractionDB.created_at.desc()).limit(limit).all()
    return [{
        "jd_key": r.jd_key, "canonical": r.canonical, "type": r.skill_type,
        "surface": r.surface, "in_ontology": bool(r.in_ontology),
    } for r in rows]


@router.get("/stats")
def stats(db=Depends(get_db)):
    corpus_total = db.execute(text(
        "SELECT count(*) FROM jd_raw WHERE description IS NOT NULL AND length(description) > 200"
    )).scalar()
    jds_done = db.query(SkillJdExtractionDB.jd_key).distinct().count()
    return {
        "corpus_total": corpus_total,
        "jds_done": jds_done,
        "jds_remaining": (corpus_total or 0) - jds_done,
        "ontology": db.query(SkillOntologyDB).count(),
        "ontology_learned": db.query(SkillOntologyDB).filter(SkillOntologyDB.status == "learned").count(),
        "aliases": db.query(SkillAliasDB).count(),
        "candidates_pending": db.query(SkillCandidateDB).filter(SkillCandidateDB.decision == "pending").count(),
        "candidates_gray": db.query(SkillCandidateDB).filter(SkillCandidateDB.decision == "gray").count(),
        "candidates_approved": db.query(SkillCandidateDB).filter(SkillCandidateDB.decision == "approved").count(),
        "extractions": db.query(SkillJdExtractionDB).count(),
        "extractions_in_ontology": db.query(SkillJdExtractionDB).filter(SkillJdExtractionDB.in_ontology == 1).count(),
        "total_users": db.query(UserDB).count(),
        "total_cvs": db.query(UserCVDB).count(),
    }


@router.get("/jd-quality")
def jd_quality_stats(db=Depends(get_db)):
    """Thống kê chất lượng toàn bộ jd_raw (không gọi LLM)."""
    return get_quality_stats(db)


@router.post("/jd-evaluate")
def jd_evaluate(
    n: int = Query(20, ge=1, le=200),
    threshold: int = Query(70, ge=0, le=100),
    db=Depends(get_db),
):
    """UNIFIED auto-evaluate: clean fields (auto-save safe ones) + learn skills, 1 LLM call/JD."""
    return evaluate_and_save(db, n=n, threshold=threshold)


@router.post("/jd-field")
def jd_field(payload: dict = Body(...), db=Depends(get_db)):
    """Lưu 1 field do người chọn (vd conflict → 'dùng Mới')."""
    return update_jd_field(db, payload.get("jd_key"), payload.get("field"), payload.get("value"))


@router.post("/jd-clean/preview")
def jd_clean_preview(
    n: int = Query(10, ge=1, le=50),
    threshold: int = Query(70, ge=0, le=100),
    db=Depends(get_db),
):
    """LLM re-parse n JD có quality score < threshold. Trả về kết quả (không lưu)."""
    return preview_clean_batch(db, n=n, score_threshold=threshold)


@router.post("/jd-clean/approve")
def jd_clean_approve(
    payload: list = Body(...),
    db=Depends(get_db),
):
    """Lưu kết quả đã duyệt vào DB."""
    return approve_clean_batch(db, payload)


@router.get("/jd-list")
def jd_list(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    min_score: int = Query(0, ge=0, le=100),
    max_score: int = Query(100, ge=0, le=100),
    parse_version: str | None = Query(None),
    db=Depends(get_db),
):
    """Danh sách JD kèm quality score từng field — dùng cho review table."""
    from sqlalchemy import text as _text
    from services.jd_cleaner import quality_score as _qs
    import json

    where = ["description IS NOT NULL", "length(description) > 200"]
    params: dict = {"lim": limit, "off": offset}
    if parse_version == "llm-v1":
        where.append("parse_version = 'llm-v1'")
    elif parse_version == "rule-v1":
        where.append("parse_version = 'rule-v1'")
    elif parse_version == "none":
        where.append("parse_version IS NULL")

    where_sql = " AND ".join(where)
    rows = db.execute(_text(f"""
        SELECT jd_key, source, title, company, location,
               salary_min, salary_max, salary_currency,
               seniority, exp_level, work_mode,
               min_exp, max_exp, degree_required,
               skills_canonical, description_summary,
               parse_version, left(description, 300) as desc_preview
        FROM jd_raw
        WHERE {where_sql}
        ORDER BY parse_version NULLS FIRST, jd_key
        LIMIT :lim OFFSET :off
    """), params).mappings().all()

    result = []
    for r in rows:
        d = dict(r)
        sc = _qs(d)
        if sc < min_score or sc > max_score:
            continue
        skills = d.get("skills_canonical")
        if isinstance(skills, str):
            try: skills = json.loads(skills)
            except: skills = []
        result.append({
            "jd_key":       d["jd_key"],
            "source":       d["source"],
            "title":        d["title"],
            "company":      d["company"],
            "location":     d["location"],
            "salary":       f"{d['salary_min']}-{d['salary_max']} {d['salary_currency'] or ''}" if d.get("salary_min") else None,
            "seniority":    d["seniority"],
            "work_mode":    d["work_mode"],
            "exp":          f"{d['min_exp']}-{d['max_exp']}yr" if d.get("min_exp") is not None else None,
            "degree":       d["degree_required"],
            "skills_count": len(skills) if isinstance(skills, list) else 0,
            "has_summary":  bool(d.get("description_summary") and not (d.get("description_summary") or "").startswith((d.get("desc_preview") or "")[:40])),
            "parse_version": d["parse_version"],
            "quality_score": sc,
            "desc_preview": d["desc_preview"],
        })

    # count tổng (không filter score để pagination đúng)
    total = db.execute(_text(f"SELECT count(*) FROM jd_raw WHERE {where_sql}"), params).scalar()
    return {"total": total, "items": result}


@router.get("/users")
def list_users(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), db=Depends(get_db)):
    """Fetch all users."""
    total = db.query(UserDB).count()
    users = db.query(UserDB).order_by(UserDB.created_at.desc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "items": [{
            "id": u.id,
            "email": u.email,
            "created_at": u.created_at.isoformat() if u.created_at else None
        } for u in users]
    }

@router.get("/users/{user_id}")
def get_user_details(user_id: str, db=Depends(get_db)):
    u = db.query(UserDB).filter(UserDB.id == user_id).first()
    if not u:
        return {"error": "User not found"}
    cvs = db.query(UserCVDB).filter(UserCVDB.user_id == user_id).all()
    return {
        "id": u.id,
        "email": u.email,
        "created_at": u.created_at.isoformat() if u.created_at else None,
        "cv_count": len(cvs),
        "cvs": [{
            "doc_id": c.doc_id,
            "target_role": c.target_role,
            "years_experience": c.years_experience,
            "updated_at": c.updated_at.isoformat() if c.updated_at else None
        } for c in cvs]
    }

@router.delete("/users/{user_id}")
def delete_user(user_id: str, db=Depends(get_db)):
    """Delete a user and cascade their data."""
    u = db.query(UserDB).filter(UserDB.id == user_id).first()
    if not u:
        return {"deleted": False, "reason": "User not found"}
    db.query(UserCVDB).filter(UserCVDB.user_id == user_id).delete()
    db.delete(u)
    db.commit()
    return {"deleted": True, "user_id": user_id}

@router.get("/cvs")
def list_cvs(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), db=Depends(get_db)):
    """Fetch all CVs."""
    total = db.query(UserCVDB).count()
    cvs = db.query(UserCVDB).order_by(UserCVDB.updated_at.desc()).offset(offset).limit(limit).all()
    # Map user_id to email if possible
    user_ids = [c.user_id for c in cvs]
    users = db.query(UserDB).filter(UserDB.id.in_(user_ids)).all()
    email_map = {u.id: u.email for u in users}
    
    return {
        "total": total,
        "items": [{
            "user_id": c.user_id,
            "email": email_map.get(c.user_id, "Unknown"),
            "doc_id": c.doc_id,
            "target_role": c.target_role,
            "years_experience": c.years_experience,
            "skill_count": len(c.skills_with_recency or []),
            "updated_at": c.updated_at.isoformat() if c.updated_at else None
        } for c in cvs]
    }

@router.get("/cvs/{user_id}/{doc_id}")
def get_cv_details(user_id: str, doc_id: str, db=Depends(get_db)):
    cv = db.query(UserCVDB).filter(UserCVDB.user_id == user_id, UserCVDB.doc_id == doc_id).first()
    if not cv:
        return {"error": "CV not found"}
    user = db.query(UserDB).filter(UserDB.id == user_id).first()
    return {
        "user_id": cv.user_id,
        "email": user.email if user else "Unknown",
        "doc_id": cv.doc_id,
        "target_role": cv.target_role,
        "years_experience": cv.years_experience,
        "preferred_location": cv.preferred_location,
        "skills_with_recency": cv.skills_with_recency,
        "profile_extras": cv.profile_extras,
        "updated_at": cv.updated_at.isoformat() if cv.updated_at else None
    }

@router.delete("/cvs/{user_id}/{doc_id}")
def delete_cv(user_id: str, doc_id: str, db=Depends(get_db)):
    """Delete a specific CV."""
    cv = db.query(UserCVDB).filter(UserCVDB.user_id == user_id, UserCVDB.doc_id == doc_id).first()
    if not cv:
        return {"deleted": False, "reason": "CV not found"}
    db.delete(cv)
    db.commit()
    return {"deleted": True, "user_id": user_id, "doc_id": doc_id}
