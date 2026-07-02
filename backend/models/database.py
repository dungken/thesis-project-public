from datetime import datetime

from sqlalchemy import Column, String, Float, Integer, JSON, DateTime, Index
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class UserDB(Base):
    """User profile table."""
    __tablename__ = "users"
    id = Column(String, primary_key=True)  # Mapped from email hash
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=True)  # Nullable for Google-only users
    created_at = Column(DateTime, default=datetime.utcnow)


class FreshnessHistoryDB(Base):
    """Tuần 11 — append-only history of Freshness Score per (user, role, day).

    Lets the dashboard plot the time-series and lets the alert pipeline diff
    consecutive snapshots to fire skill alerts (per §3.2.5).
    """
    __tablename__ = "skill_freshness_history"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, index=True, nullable=False)
    doc_id = Column(String, nullable=False, default="default")  # time-series riêng theo từng CV
    role = Column(String, nullable=False)
    snapshot_date = Column(DateTime, nullable=False, default=datetime.utcnow)
    score = Column(Float, nullable=False)
    contributions = Column(JSON, default=list)  # serialized SkillContribution[]
    cold_start = Column(Integer, default=0)     # 0/1 bool

    __table_args__ = (
        Index("idx_fresh_user_doc_date", "user_id", "doc_id", "snapshot_date"),
    )


class UserCVDB(Base):
    """Tuần 14 + Tuần 16 — per-user CV state. Source of truth for the
    `/health-score`, `/skill-alerts`, `/opportunity-window` endpoints.

    skills_with_recency is a list of {name, last_used_year} dicts so the
    Freshness engine can compute recency per skill without re-running NER.

    years_experience, preferred_location, preferred_work_modes — Tuần 16:
    needed for realistic JD matching (§3.1 / §3.2 — beyond pure skill set).
    """
    __tablename__ = "skill_user_cv"
    user_id = Column(String, primary_key=True)
    # Tách CV theo document (frontend docId) — mỗi (user, doc) là một CV độc lập,
    # được chấm điểm/phân tích riêng. "default" cho call không kèm doc_id.
    doc_id = Column(String, primary_key=True, default="default")
    target_role = Column(String, nullable=False, default="backend")
    skills_with_recency = Column(JSON, nullable=False, default=list)
    years_experience = Column(Float)              # total years across all jobs; None = unknown
    preferred_location = Column(String(128))       # "HCM" / "Hà Nội" / "Đà Nẵng" / "Remote"
    preferred_work_modes = Column(JSON, default=list)  # ["onsite","hybrid","remote"]
    # Multi-criteria Freshness 8-dim profile (Tuần 11 — chuong3/3.2).
    # JSON shape: {seniority, past_job_titles, num_projects, project_skill_counts,
    #              degree, major, achievement_text, language_text,
    #              has_contact, has_summary, has_education, has_experience,
    #              has_skills, has_projects}
    profile_extras = Column(JSON, default=dict)
    # Tuần 17 — cross-device persistence. `name` is the history label shown in the
    # CV list; `full_cv` is the complete parse result (structured fields + raw_text)
    # so the editable CV can be restored on any device, not just the browser that
    # created it (previously these lived only in localStorage).
    name = Column(String(200))
    full_cv = Column(JSON, default=dict)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class FreshnessAlertDB(Base):
    """Tuần 11 — fired when score drops materially between snapshots.

    Threshold from §3.2.5: drop > 5 points.
    """
    __tablename__ = "skill_freshness_alerts"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, index=True, nullable=False)
    doc_id = Column(String, nullable=False, default="default")
    role = Column(String, nullable=False)
    fired_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    prev_score = Column(Float, nullable=False)
    new_score = Column(Float, nullable=False)
    delta = Column(Float, nullable=False)
    reason = Column(String, default="")  # human-readable summary


class CourseDB(Base):
    """Course Catalog Table"""
    __tablename__ = "skill_courses"
    id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    platform = Column(String)
    url = Column(String)
    rating = Column(Float)
    duration_hours = Column(Float)
    price = Column(Float)
    level = Column(String)
    skills = Column(JSON)  # Store skills as JSON array

class BookmarkDB(Base):
    """User Bookmarks Table"""
    __tablename__ = "skill_bookmarks"
    id = Column(Integer, primary_key=True, autoincrement=True)
    course_id = Column(String, index=True)
    user_id = Column(String, index=True)

class ProgressDB(Base):
    """User Course Progress Table"""
    __tablename__ = "skill_course_progress"
    id = Column(Integer, primary_key=True, autoincrement=True)
    course_id = Column(String, index=True)
    user_id = Column(String, index=True)
    completion_rate = Column(Float, default=0.0)


class SkillOntologyDB(Base):
    """Living canonical skill vocabulary (was the hardcoded SKILL_ONTOLOGY dict).

    DB is now the source of truth so the ontology can GROW: seeded skills have
    status='seed', skills promoted by the learning loop have status='learned'.
    """
    __tablename__ = "skill_ontology"
    id = Column(Integer, primary_key=True, autoincrement=True)
    canonical = Column(String(128), unique=True, nullable=False, index=True)
    skill_type = Column(String(24), nullable=False, default="tech")  # tech|language|soft|methodology|certification
    category = Column(String(80))          # top-level category (from seed), optional
    status = Column(String(16), nullable=False, default="seed")  # seed|learned
    source = Column(String(16), default="seed")  # seed|llm
    version_added = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class SkillAliasDB(Base):
    """Surface form -> canonical. This is where learned mappings live,
    e.g. ('học máy' [vi]) -> 'Machine Learning'."""
    __tablename__ = "skill_alias"
    id = Column(Integer, primary_key=True, autoincrement=True)
    alias = Column(String(180), nullable=False, index=True)      # lowercase surface form
    canonical = Column(String(128), nullable=False, index=True)  # -> skill_ontology.canonical
    lang = Column(String(4), default="en")   # en|vi
    freq = Column(Integer, default=1)
    status = Column(String(16), default="seed")  # seed|learned
    created_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index("ix_skill_alias_uniq", "alias", "canonical", unique=True),)


class SkillCandidateDB(Base):
    """Staging pool — extracted surfaces NOT yet in the ontology. Input to the
    approval gate. One row per normalized surface; canonical_votes tracks which
    canonical the LLM proposed across JDs (consistency signal)."""
    __tablename__ = "skill_candidate"
    id = Column(Integer, primary_key=True, autoincrement=True)
    surface = Column(String(220), nullable=False)         # representative surface as written
    surface_norm = Column(String(220), nullable=False, index=True)  # dedup key
    proposed_canonical = Column(String(128))              # majority vote
    proposed_type = Column(String(24))
    lang = Column(String(4), default="en")
    freq = Column(Integer, default=1)                     # distinct JDs seen in
    canonical_votes = Column(JSON, default=dict)          # {canonical: count}
    consistency = Column(Float, default=1.0)              # majority share (0..1)
    score = Column(Float, default=0.0)
    decision = Column(String(16), default="pending")      # pending|auto_accept|gray|reject|approved|rejected
    example_evidence = Column(String(400))
    jd_keys = Column(JSON, default=list)                  # sample jd_keys
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index("ix_skill_candidate_norm", "surface_norm", unique=True),)


class SkillJdExtractionDB(Base):
    """Clean per-JD extraction output. in_ontology=1 means the skill resolved to
    the controlled vocabulary; 0 means it is staged (pending a candidate decision)."""
    __tablename__ = "skill_jd_extraction"
    id = Column(Integer, primary_key=True, autoincrement=True)
    jd_key = Column(String(64), index=True, nullable=False)
    canonical = Column(String(160), nullable=False)
    skill_type = Column(String(24))
    surface = Column(String(220))
    evidence = Column(String(500))
    verified = Column(Integer, default=1)     # passed grounding (surface really in JD)
    in_ontology = Column(Integer, default=1)  # 1=resolved to vocab, 0=staged/new
    created_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index("ix_jd_extraction_uniq", "jd_key", "canonical", unique=True),)


class UserJdStatusDB(Base):
    """Track per-user application status for each JD shown in Opportunity Window.

    Status flow: new (default, not persisted) → saved → applied → interview → rejected.
    Frontend allows free transitions. Unique per (user_id, jd_key).
    """
    __tablename__ = "skill_user_jd_status"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, index=True, nullable=False)
    doc_id = Column(String, nullable=False, default="default")  # trạng thái apply riêng theo CV
    jd_key = Column(String, index=True, nullable=False)
    status = Column(String, nullable=False)  # saved|applied|interview|rejected
    updated_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index("ix_user_jd_status_uniq", "user_id", "jd_key", unique=True),)
