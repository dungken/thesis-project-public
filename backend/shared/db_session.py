import logging
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from config import settings
from models.database import Base

logger = logging.getLogger(__name__)

# Create Engine
engine = create_engine(settings.database_url)

# Session Factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# `jd_raw` is owned by the crawler (crawler/models/database.py:JDRaw), not by the
# app's SQLAlchemy models — so Base.metadata.create_all() never creates it. On a
# fresh/unseeded DB the read-only market-intel / jobs / opportunity queries would
# then 500 (which also strips CORS headers). We create the table EMPTY here, with
# the exact crawler schema, so those queries return empty results instead. When
# the crawler runs later it writes into this same table (CREATE TABLE IF NOT
# EXISTS is a no-op once it exists).
_JD_RAW_DDL = """
CREATE TABLE IF NOT EXISTS jd_raw (
    jd_key VARCHAR(16) PRIMARY KEY,
    source VARCHAR(32) NOT NULL,
    source_id VARCHAR(255),
    title VARCHAR(512) NOT NULL,
    company VARCHAR(255),
    description TEXT,
    skills_canonical JSONB NOT NULL DEFAULT '[]'::jsonb,
    skills_raw JSONB DEFAULT '[]'::jsonb,
    salary_min INTEGER,
    salary_max INTEGER,
    salary_currency VARCHAR(8),
    location VARCHAR(128),
    exp_level VARCHAR(16),
    role VARCHAR(128),
    role_group VARCHAR(64),
    posted_date DATE NOT NULL,
    first_seen TIMESTAMP NOT NULL DEFAULT now(),
    last_seen TIMESTAMP NOT NULL DEFAULT now(),
    url TEXT,
    min_exp INTEGER,
    max_exp INTEGER,
    seniority VARCHAR(16),
    skills_required JSONB DEFAULT '[]'::jsonb,
    skills_preferred JSONB DEFAULT '[]'::jsonb,
    degree_required VARCHAR(64),
    work_mode VARCHAR(16),
    description_summary TEXT,
    parsed_at TIMESTAMP,
    parse_version VARCHAR(16),
    job_group_id VARCHAR(16)
);
"""

# Also crawler-owned (crawler/models/database.py:SkillTrend). The freshness /
# CV-health / scarcity engines read it; on a fresh DB it's absent → 500.
_SKILL_TRENDS_DDL = """
CREATE TABLE IF NOT EXISTS skill_trends (
    id SERIAL PRIMARY KEY,
    skill_canonical VARCHAR(255) NOT NULL,
    snapshot_date DATE NOT NULL,
    window_days INTEGER NOT NULL DEFAULT 7,
    role VARCHAR(128),
    location VARCHAR(64),
    demand_count INTEGER NOT NULL DEFAULT 0,
    CONSTRAINT uq_skill_trend UNIQUE (skill_canonical, snapshot_date, window_days, role, location)
);
CREATE INDEX IF NOT EXISTS idx_trends_skill_date ON skill_trends (skill_canonical, snapshot_date);
"""

# Tuần 17 — create_all() never ALTERs existing tables, so add the new
# cross-device CV columns to skill_user_cv if the table predates them.
_USER_CV_MIGRATION = """
ALTER TABLE skill_user_cv ADD COLUMN IF NOT EXISTS name VARCHAR(200);
ALTER TABLE skill_user_cv ADD COLUMN IF NOT EXISTS full_cv JSONB DEFAULT '{}'::jsonb;
"""

def init_db():
    """Initialize Postgres tables."""
    try:
        Base.metadata.create_all(bind=engine)
        with engine.begin() as conn:
            # job_search.py uses unaccent() for diacritic-insensitive matching;
            # the extension ships with Postgres but must be enabled per-database
            # (it isn't on a fresh Neon DB → every `q` search would 500).
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS unaccent"))
            conn.execute(text(_JD_RAW_DDL))
            conn.execute(text(_SKILL_TRENDS_DDL))
            conn.execute(text(_USER_CV_MIGRATION))
        logger.info("Skill Service Database initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")

def get_db():
    """FastAPI Dependency for database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
