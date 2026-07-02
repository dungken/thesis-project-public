import pytest
from datetime import date
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from models.database import Base
from services.ontology import SkillOntology
from services.freshness_engine import (
    MultiCriteriaFreshnessEngine,
    CVProfileInput,
    CVSkillInput,
    CVFreshnessEngine
)

# Setup in-memory sqlite db for tests
engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture
def db_session():
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)

@pytest.fixture
def mock_ontology():
    # Simple mock ontology
    class MockOntology:
        def __init__(self):
            self.canonical = {"reactjs": "react", "node.js": "nodejs"}
            self.graph_in = {}
            self.graph_out = {}
            self.skill_to_category = {"react": "Frontend Development", "nodejs": "Backend Development"}
    return MockOntology()

@pytest.fixture
def engine_instance(mock_ontology):
    return MultiCriteriaFreshnessEngine(ontology=mock_ontology)

def test_dim_experience_fresher(engine_instance):
    profile = CVProfileInput(
        role="backend",
        seniority="fresher",
        years_experience=0.0
    )
    score, detail = engine_instance._dim_experience(profile)
    # Fresher baseline is 70, relevance 0.75 if no past_job_titles
    assert score == 70.0 * 0.75

def test_dim_experience_mid_with_exp(engine_instance):
    profile = CVProfileInput(
        role="backend",
        seniority="mid",
        years_experience=3.0,
        past_job_titles=["backend engineer"]
    )
    score, detail = engine_instance._dim_experience(profile)
    # Target is 3.0, years is 3.0 -> coverage 1.0. Title matches role perfectly -> relevance 1.0
    assert score == 100.0

def test_dim_project_junior(engine_instance):
    profile = CVProfileInput(
        seniority="junior",
        num_projects=3,
        project_skill_counts=[3, 4, 5]
    )
    score, detail = engine_instance._dim_project(profile)
    # Target 3, density = (3+4+5)/(3*5) = 12/15 = 0.8 -> coverage = min(1, 3/3) = 1.0. Score = 100 * 1 * 0.8 = 80
    assert score == 80.0

def test_dim_education_bachelor_it(engine_instance):
    profile = CVProfileInput(
        degree="bachelor",
        major="kỹ thuật phần mềm"
    )
    score, detail = engine_instance._dim_education(profile)
    # Base 80, major contains "kỹ thuật phần mềm" -> +10 bonus = 90
    assert score == 90.0

def test_dim_completeness_missing_fields(engine_instance):
    profile = CVProfileInput(
        role="backend",
        seniority="fresher",
        has_education=False,
        has_experience=False,
        has_projects=False,
        has_skills=False,
        has_summary=False,
        has_contact=False
    )
    score, detail = engine_instance._dim_completeness(profile)
    assert score <= 50.0 # Score should be low if everything is missing

def test_dim_experience_zero_years_mid(engine_instance):
    # A mid-level dev claiming 0 years -> should get very low coverage
    profile = CVProfileInput(
        role="backend",
        seniority="mid",
        years_experience=0.0,
        past_job_titles=[]
    )
    score, detail = engine_instance._dim_experience(profile)
    # Target for mid is 3.0, coverage is 0/3.0 = 0.0
    assert score == 0.0
    assert "0% target" in detail.summary
