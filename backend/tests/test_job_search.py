"""Unit tests for job_search pure helpers (Phase 1).

The SQL in search_jobs/get_job_detail is Postgres-specific (= ANY, ::text,
NULLS LAST) so it isn't exercised against the in-memory SQLite used elsewhere;
instead we test the clause-building, facet-exclusion, and row-mapping logic that
carries the behaviour.
"""
from datetime import date

from services.job_search import (
    DEFAULT_SOURCES,
    FACET_DIMENSIONS,
    _build_clauses,
    _row_to_item,
    _where,
)


def _clauses(**kw):
    base = dict(
        q=None, role_groups=[], seniorities=[], work_modes=[],
        locations=[], sources=[], salary_min=None, days=None,
    )
    base.update(kw)
    return _build_clauses(**base)


def test_default_source_when_none_given():
    clauses, params = _clauses()
    assert clauses == {"source": "LOWER(source) = ANY(:sources)"}
    assert params["sources"] == DEFAULT_SOURCES


def test_keyword_single_token():
    clauses, params = _clauses(q="Java")
    assert "q" in clauses
    assert params["q0"] == "%Java%"
    # full description searched too, accent-insensitive via unaccent()
    assert "unaccent(description) ILIKE unaccent(:q0)" in clauses["q"]


def test_keyword_tokenized_and():
    """Multi-word query → each token ANDed, order-independent."""
    clauses, params = _clauses(q="backend java")
    assert params["q0"] == "%backend%"
    assert params["q1"] == "%java%"
    assert " AND " in clauses["q"]  # tokens joined by AND, not one phrase


def test_each_filter_adds_clause_and_param():
    clauses, params = _clauses(
        role_groups=["web_application_development"],
        seniorities=["senior", "mid"],
        work_modes=["remote"],
        locations=["Ho Chi Minh"],
        sources=["itviec"],
        salary_min=20_000_000,
        days=30,
    )
    assert params["role_groups"] == ["web_application_development"]
    assert params["db_seniorities"] == ["senior", "mid"]
    assert params["work_modes"] == ["remote"]
    assert params["loc_0"] == "%Ho Chi Minh%"  # location matched accent/space-insensitively
    assert params["sources"] == ["itviec"]  # explicit overrides default
    assert params["salary_min"] == 20_000_000
    assert isinstance(params["start"], date)
    for key in ("role_group", "seniority", "work_mode", "location", "salary", "days"):
        assert key in clauses


def test_where_joins_all_clauses():
    clauses, _ = _clauses(seniorities=["senior"], work_modes=["remote"])
    where = _where(clauses)
    assert " AND " in where
    assert "LOWER(seniority) = ANY(:db_seniorities)" in where
    assert "LOWER(work_mode) = ANY(:work_modes)" in where


def test_where_excludes_named_dimension():
    """Facet for a dimension must NOT constrain by its own filter."""
    clauses, _ = _clauses(seniorities=["senior"], work_modes=["remote"])
    where = _where(clauses, exclude="seniority")
    assert "LOWER(seniority) = ANY(:db_seniorities)" not in where
    assert "LOWER(work_mode) = ANY(:work_modes)" in where  # other dims still applied


def test_where_empty_is_true():
    assert _where({}) == "TRUE"


def test_facet_dimensions_stable():
    assert FACET_DIMENSIONS == ("role_group", "seniority", "work_mode", "source")


def test_row_to_item_maps_and_caps_skills():
    skills = [f"skill{i}" for i in range(20)] + [123, None]  # noise mixed in
    row = (
        "abc123", "Senior Java Dev", "ACME", "backend-developer",
        "web_application_development", "Ho Chi Minh", "senior", "remote",
        20_000_000, 40_000_000, "VND", date(2026, 6, 1),
        "https://x/y", "itviec", skills, "summary text",
    )
    item = _row_to_item(row)
    assert item["jd_key"] == "abc123"
    assert item["title"] == "Senior Java Dev"
    assert item["posted_date"] == "2026-06-01"
    assert item["salary_max"] == 40_000_000
    # non-strings filtered out, capped at 12
    assert len(item["skills"]) == 12
    assert all(isinstance(s, str) for s in item["skills"])


def test_row_to_item_handles_null_company_and_skills():
    row = (
        "k", "T", None, None, None, None, None, None,
        None, None, None, None, None, "topcv", None, None,
    )
    item = _row_to_item(row)
    assert item["company"] == ""
    assert item["skills"] == []
    assert item["posted_date"] == ""
