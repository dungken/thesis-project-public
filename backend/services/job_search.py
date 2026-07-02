"""Job search service — keyword + filter search over `jd_raw` (Phase 1).

Pure SQL, no CV needed. The AI re-rank layer (Phase 2) lives in routers/jobs.py
and reuses `services.opportunity_window.score_jd_against_cv`.

Design notes:
- Faceted dimensions (role_group, seniority, work_mode, source, location) are
  counted with all OTHER filters applied but NOT their own — so multi-select in
  one dimension doesn't zero out its sibling counts (standard facet behaviour).
- Base filters (keyword `q`, `salary_min`, `days`) always apply, incl. to facets.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

DEFAULT_SOURCES = ["itviec", "topcv"]
FACET_DIMENSIONS = ("role_group", "seniority", "work_mode", "source")
LOCATION_FACET_LIMIT = 15

SORT_SQL = {
    "newest": "posted_date DESC NULLS LAST",
    "salary": "COALESCE(salary_max, salary_min) DESC NULLS LAST, posted_date DESC",
    # relevance: title hit first, then recency. Only meaningful when q is set;
    # falls back to newest ordering when no keyword.
    "relevance": "posted_date DESC NULLS LAST",
}

# Columns selected for list cards — index-mapped in _row_to_item.
_SELECT_COLS = """
    jd_key, title, company, role, role_group, location, seniority, work_mode,
    salary_min, salary_max, salary_currency, posted_date, url, source,
    skills_canonical, description_summary,
    skills_required, skills_preferred, min_exp, max_exp, last_seen
"""


def _build_clauses(
    *,
    q: Optional[str],
    role_groups: list[str],
    seniorities: list[str],
    work_modes: list[str],
    locations: list[str],
    sources: list[str],
    salary_min: Optional[int],
    days: Optional[int],
) -> tuple[dict[str, str], dict]:
    """Return (clauses_by_key, params). Each clause is a standalone SQL boolean.

    Keys for faceted dims match FACET_DIMENSIONS + 'location'; base filters use
    keys 'q'/'salary'/'days'/'source_default'. The caller decides which to AND.
    """
    clauses: dict[str, str] = {}
    params: dict = {}

    # Base: only real crawl sources unless caller narrows further.
    if sources:
        clauses["source"] = "LOWER(source) = ANY(:sources)"
        params["sources"] = [s.lower() for s in sources]
    else:
        clauses["source"] = "LOWER(source) = ANY(:sources)"
        params["sources"] = [s.lower() for s in DEFAULT_SOURCES]

    if q and q.strip():
        # Tokenize: mỗi từ phải xuất hiện (AND) ở BẤT KỲ cột nào — bỏ ràng buộc
        # khớp nguyên cụm/đúng thứ tự (vd "backend java" = "java backend"), và
        # quét cả `description` đầy đủ (nhiều JD có summary NULL hoặc từ khóa chỉ
        # nằm trong mô tả). Mỗi token là một param riêng :q0, :q1, ...
        token_clauses = []
        for i, tok in enumerate(q.split()):
            p = f"q{i}"
            params[p] = f"%{tok}%"
            # unaccent() cả 2 vế → "lap trinh" khớp "lập trình" và ngược lại
            # (ILIKE phân biệt dấu; gõ không dấu là kiểu phổ biến ở VN).
            token_clauses.append(
                f"(unaccent(title) ILIKE unaccent(:{p}) "
                f"OR unaccent(company) ILIKE unaccent(:{p}) "
                f"OR unaccent(description) ILIKE unaccent(:{p}) "
                f"OR unaccent(description_summary) ILIKE unaccent(:{p}) "
                f"OR unaccent(skills_canonical::text) ILIKE unaccent(:{p}))"
            )
        if token_clauses:
            clauses["q"] = "(" + " AND ".join(token_clauses) + ")"

    if role_groups:
        clauses["role_group"] = "LOWER(role_group) = ANY(:role_groups)"
        params["role_groups"] = [r.lower() for r in role_groups]
    if seniorities:
        parts = []
        if "intern" in seniorities or "fresher" in seniorities:
            parts.append("(LOWER(seniority) IN ('intern', 'fresher') OR min_exp = 0)")
        db_sens = [s.lower() for s in seniorities if s not in ("intern", "fresher")]
        if db_sens:
            parts.append("LOWER(seniority) = ANY(:db_seniorities)")
            params["db_seniorities"] = db_sens
        if parts:
            clauses["seniority"] = "(" + " OR ".join(parts) + ")"
    if work_modes:
        clauses["work_mode"] = "LOWER(work_mode) = ANY(:work_modes)"
        params["work_modes"] = [w.lower() for w in work_modes]
    if locations:
        # Khớp địa điểm bất kể dấu + khoảng trắng: "hanoi" ↔ "Hà Nội",
        # "ho chi minh" ↔ "Hồ Chí Minh (mới)". Exact match cũ trả 0 vì
        # "hanoi" != "hà nội".
        loc_parts = []
        for i, l in enumerate(locations):
            k = f"loc_{i}"
            loc_parts.append(
                f"REPLACE(unaccent(LOWER(location)), ' ', '') LIKE REPLACE(unaccent(LOWER(:{k})), ' ', '')"
            )
            params[k] = f"%{l}%"
        clauses["location"] = "(" + " OR ".join(loc_parts) + ")"
    if salary_min:
        # Quy lương JD về VND trước khi so (salary_min input là VND, vd 30tr).
        # JD quote USD (vd 2000) nếu không nhân tỷ giá sẽ bị loại oan.
        clauses["salary"] = (
            "COALESCE(salary_max, salary_min) * "
            "(CASE WHEN salary_currency = 'USD' THEN 24500 ELSE 1 END) >= :salary_min"
        )
        params["salary_min"] = salary_min
    if days:
        clauses["days"] = "posted_date >= :start"
        params["start"] = date.today() - timedelta(days=days)

    return clauses, params


def _where(clauses: dict[str, str], exclude: Optional[str] = None) -> str:
    parts = [sql for key, sql in clauses.items() if key != exclude]
    return " AND ".join(parts) if parts else "TRUE"


def _row_to_item(r) -> dict:
    skills = [s for s in (r[14] or []) if isinstance(s, str)]
    last_seen = r[20] if len(r) > 20 else None
    
    # Check if last_seen is more than 3 days ago (i.e. expired)
    is_expired = False
    if last_seen and isinstance(last_seen, datetime):
        is_expired = last_seen < datetime.now() - timedelta(days=3)
        
    return {
        "jd_key": r[0],
        "title": r[1],
        "company": r[2] or "",
        "role": r[3],
        "role_group": r[4],
        "location": r[5],
        "seniority": r[6],
        "work_mode": r[7],
        "salary_min": r[8],
        "salary_max": r[9],
        "salary_currency": r[10],
        "posted_date": r[11].isoformat() if r[11] else "",
        "url": r[12],
        "source": r[13],
        "skills": skills[:12],
        "description_summary": r[15],
        "skills_required": r[16] if len(r) > 16 else [],
        "skills_preferred": r[17] if len(r) > 17 else [],
        "min_exp": r[18] if len(r) > 18 else None,
        "max_exp": r[19] if len(r) > 19 else None,
        "is_expired": is_expired,
    }


def search_jobs(
    db: Session,
    *,
    q: Optional[str] = None,
    role_groups: Optional[list[str]] = None,
    seniorities: Optional[list[str]] = None,
    work_modes: Optional[list[str]] = None,
    locations: Optional[list[str]] = None,
    sources: Optional[list[str]] = None,
    salary_min: Optional[int] = None,
    days: Optional[int] = None,
    sort: str = "newest",
    page: int = 1,
    page_size: int = 20,
) -> tuple[list[dict], int, dict]:
    """Return (items, total, facets)."""
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    sort_clause = SORT_SQL.get(sort, SORT_SQL["newest"])

    clauses, params = _build_clauses(
        q=q,
        role_groups=role_groups or [],
        seniorities=seniorities or [],
        work_modes=work_modes or [],
        locations=locations or [],
        sources=sources or [],
        salary_min=salary_min,
        days=days,
    )
    where_all = _where(clauses)

    # ── total ──
    total = db.execute(
        text(f"SELECT COUNT(*) FROM jd_raw WHERE {where_all}"), params
    ).scalar() or 0

    # ── page of results ──
    relevance_prefix = ""
    extra: dict = {}
    if sort == "relevance" and q and q.strip():
        # Whole-phrase title hits rank above scattered-token / body hits.
        extra["q_phrase"] = f"%{q.strip()}%"
        relevance_prefix = "(CASE WHEN unaccent(title) ILIKE unaccent(:q_phrase) THEN 0 ELSE 1 END), "
    rows = db.execute(
        text(
            f"""
            SELECT {_SELECT_COLS}
            FROM jd_raw
            WHERE {where_all}
            ORDER BY {relevance_prefix}{sort_clause}
            LIMIT :limit OFFSET :offset
            """
        ),
        {**params, **extra, "limit": page_size, "offset": (page - 1) * page_size},
    ).fetchall()
    items = [_row_to_item(r) for r in rows]

    facets = _compute_facets(db, clauses, params)
    return items, int(total), facets


def _compute_facets(db: Session, clauses: dict[str, str], params: dict) -> dict:
    """For each faceted dimension, count grouped values applying all OTHER
    filters (not the dimension's own) so multi-select stays additive."""
    facets: dict[str, list[dict]] = {}
    for dim in FACET_DIMENSIONS:
        where = _where(clauses, exclude=dim)
        if dim == "seniority":
            rows = db.execute(
                text(
                    f"""
                    WITH s_data AS (
                        SELECT 
                          CASE 
                            WHEN min_exp = 0 THEN 'fresher' 
                            ELSE seniority 
                          END AS val 
                        FROM jd_raw 
                        WHERE {where} AND (seniority IS NOT NULL OR min_exp = 0)
                    )
                    SELECT val AS value, COUNT(*) AS cnt
                    FROM s_data
                    WHERE val IS NOT NULL
                    GROUP BY val
                    ORDER BY cnt DESC
                    """
                ),
                params,
            ).fetchall()
        else:
            rows = db.execute(
                text(
                    f"""
                    SELECT {dim} AS value, COUNT(*) AS cnt
                    FROM jd_raw
                    WHERE {where} AND {dim} IS NOT NULL
                    GROUP BY {dim}
                    ORDER BY cnt DESC
                    """
                ),
                params,
            ).fetchall()
        facets[dim] = [{"value": r[0], "count": int(r[1])} for r in rows]

    # location — same idea but capped (45 distinct values).
    loc_where = _where(clauses, exclude="location")
    loc_rows = db.execute(
        text(
            f"""
            SELECT location AS value, COUNT(*) AS cnt
            FROM jd_raw
            WHERE {loc_where} AND location IS NOT NULL
            GROUP BY location
            ORDER BY cnt DESC
            LIMIT :loc_limit
            """
        ),
        {**params, "loc_limit": LOCATION_FACET_LIMIT},
    ).fetchall()
    facets["location"] = [{"value": r[0], "count": int(r[1])} for r in loc_rows]
    return facets


def get_job_detail(db: Session, jd_key: str) -> Optional[dict]:
    """Full JD row for the detail view."""
    r = db.execute(
        text(
            """
            SELECT jd_key, title, company, role, role_group, location, seniority,
                   work_mode, salary_min, salary_max, salary_currency, posted_date,
                   url, source, skills_canonical, skills_required, skills_preferred,
                   description, description_summary, min_exp, max_exp, degree_required, last_seen
            FROM jd_raw
            WHERE jd_key = :jd_key
            """
        ),
        {"jd_key": jd_key},
    ).fetchone()
    if r is None:
        return None
    as_list = lambda v: [s for s in (v or []) if isinstance(s, str)]
    
    last_seen = r[22]
    is_expired = False
    if last_seen and isinstance(last_seen, datetime):
        is_expired = last_seen < datetime.now() - timedelta(days=3)
        
    return {
        "jd_key": r[0],
        "title": r[1],
        "company": r[2] or "",
        "role": r[3],
        "role_group": r[4],
        "location": r[5],
        "seniority": r[6],
        "work_mode": r[7],
        "salary_min": r[8],
        "salary_max": r[9],
        "salary_currency": r[10],
        "posted_date": r[11].isoformat() if r[11] else "",
        "url": r[12],
        "source": r[13],
        "skills": as_list(r[14]),
        "skills_required": as_list(r[15]),
        "skills_preferred": as_list(r[16]),
        "description": r[17],
        "description_summary": r[18],
        "min_exp": r[19],
        "max_exp": r[20],
        "degree_required": r[21],
        "is_expired": is_expired,
    }
