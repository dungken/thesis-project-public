"""Tuần 14 + Tuần 16 — per-user CV state persisted in Postgres.

Source of truth for `/health-score`, `/skill-alerts`, `/opportunity-window`,
and `/learning-path/me`. Decoupled from auth: callers pass `user_id`. When
auth lands we resolve `user_id` from the JWT before calling here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from models.database import UserCVDB

DEFAULT_DOC_ID = "default"


@dataclass
class CVRecord:
    user_id: str
    doc_id: str
    target_role: str
    skills_with_recency: list[dict]  # [{"name": str, "last_used_year": int|None}, ...]
    updated_at: datetime
    years_experience: Optional[float] = None
    preferred_location: Optional[str] = None
    preferred_work_modes: list[str] = field(default_factory=list)
    profile_extras: dict = field(default_factory=dict)
    name: Optional[str] = None       # history label
    full_cv: dict = field(default_factory=dict)  # complete parse result (structured + raw_text)


def _to_record(row: UserCVDB) -> CVRecord:
    return CVRecord(
        user_id=row.user_id,
        doc_id=row.doc_id,
        target_role=row.target_role,
        skills_with_recency=list(row.skills_with_recency or []),
        updated_at=row.updated_at,
        years_experience=row.years_experience,
        preferred_location=row.preferred_location,
        preferred_work_modes=list(row.preferred_work_modes or []),
        profile_extras=dict(row.profile_extras or {}),
        name=row.name,
        full_cv=dict(row.full_cv or {}),
    )


def list_cvs(db: Session, user_id: str) -> list[dict]:
    """Lightweight list of the user's CVs (no full_cv blob) for the history UI,
    newest first."""
    rows = (
        db.query(UserCVDB.doc_id, UserCVDB.name, UserCVDB.target_role, UserCVDB.updated_at)
        .filter(UserCVDB.user_id == user_id)
        .order_by(UserCVDB.updated_at.desc())
        .all()
    )
    return [
        {
            "doc_id": r.doc_id,
            "name": r.name,
            "target_role": r.target_role,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]


def get_cv(db: Session, user_id: str, doc_id: str = DEFAULT_DOC_ID) -> Optional[CVRecord]:
    row = (
        db.query(UserCVDB)
        .filter(UserCVDB.user_id == user_id, UserCVDB.doc_id == doc_id)
        .one_or_none()
    )
    return _to_record(row) if row is not None else None


def get_latest_cv(db: Session, user_id: str) -> Optional[CVRecord]:
    """Return the user's most recently updated CV, ignoring doc_id."""
    row = (
        db.query(UserCVDB)
        .filter(UserCVDB.user_id == user_id)
        .order_by(UserCVDB.updated_at.desc())
        .first()
    )
    return _to_record(row) if row is not None else None


def upsert_cv(
    db: Session,
    user_id: str,
    target_role: str,
    skills: list[dict],
    years_experience: Optional[float] = None,
    preferred_location: Optional[str] = None,
    preferred_work_modes: Optional[list[str]] = None,
    profile_extras: Optional[dict] = None,
    doc_id: str = DEFAULT_DOC_ID,
    name: Optional[str] = None,
    full_cv: Optional[dict] = None,
) -> CVRecord:
    """Insert-or-update the CV row. Caller is responsible for triggering the
    BackgroundTask that recomputes Freshness (see main.py).

    `profile_extras` carries the 6 dimensions of Multi-criteria Freshness that
    don't fit the scalar columns above: seniority, past_job_titles, num_projects,
    project_skill_counts, degree, major, achievement_text, language_text, and
    the has_* section flags. Stored as JSON for flexibility (schema may evolve
    as we add dimensions).
    """
    row = (
        db.query(UserCVDB)
        .filter(UserCVDB.user_id == user_id, UserCVDB.doc_id == doc_id)
        .one_or_none()
    )
    now = datetime.utcnow()
    modes = list(preferred_work_modes or [])
    extras = dict(profile_extras or {})
    if row is None:
        row = UserCVDB(
            user_id=user_id, doc_id=doc_id, target_role=target_role,
            skills_with_recency=skills, updated_at=now,
            years_experience=years_experience,
            preferred_location=preferred_location,
            preferred_work_modes=modes,
            profile_extras=extras,
            name=name,
            full_cv=dict(full_cv or {}),
        )
        db.add(row)
    else:
        row.target_role = target_role
        row.skills_with_recency = skills
        row.updated_at = now
        if years_experience is not None:
            row.years_experience = years_experience
        if preferred_location is not None:
            row.preferred_location = preferred_location
        if preferred_work_modes is not None:
            row.preferred_work_modes = modes
        if profile_extras is not None:
            # Shallow-merge so partial updates keep previously-set keys.
            merged = dict(row.profile_extras or {})
            merged.update(profile_extras)
            row.profile_extras = merged
        if name is not None:
            row.name = name
        if full_cv is not None:
            row.full_cv = dict(full_cv)
    db.commit()
    return _to_record(row)


def delete_cv(db: Session, user_id: str, doc_id: str = DEFAULT_DOC_ID) -> bool:
    """Delete the user's CV row + derived Freshness history/alerts so a deleted
    CV no longer shows up on the Health Dashboard. Returns True if a CV existed.

    History/alerts are removed too — keeping them would let a stale score/trend
    resurface after the source CV is gone. Imports are local to avoid a circular
    import (models.database imports nothing from here, but keep this leaf clean).
    """
    from models.database import FreshnessHistoryDB, FreshnessAlertDB

    row = (
        db.query(UserCVDB)
        .filter(UserCVDB.user_id == user_id, UserCVDB.doc_id == doc_id)
        .one_or_none()
    )
    db.query(FreshnessHistoryDB).filter(
        FreshnessHistoryDB.user_id == user_id, FreshnessHistoryDB.doc_id == doc_id
    ).delete()
    db.query(FreshnessAlertDB).filter(
        FreshnessAlertDB.user_id == user_id, FreshnessAlertDB.doc_id == doc_id
    ).delete()
    if row is not None:
        db.delete(row)
    db.commit()
    return row is not None
