"""Tuần 14 + Tuần 16 — Opportunity Window service.

Returns recent JDs that match the user's CV using a multi-dimensional fit
score, not just skill overlap:

  - skill_required_coverage  = |required ∩ owned| / |required|     (blocker)
  - skill_preferred_coverage = |preferred ∩ owned| / |preferred|   (nice-to-have)
  - exp_fit                  = how close cv_years is to JD's required range
  - location_match           = 1 if user location matches JD location, else 0
  - work_mode_match          = 1 if user accepts JD's work_mode, else 0

`match_score` is a weighted blend that emphasizes blockers (required + exp)
over nice-to-haves. Cards on the dashboard expose each dimension so the user
can see *why* the score is what it is — much more useful than a single number.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional, Union

from sqlalchemy import text
from sqlalchemy.orm import Session

# Role aliases reused from freshness_engine — JD `role` column often
# uses 'backend-developer' instead of short 'backend'.
from services.freshness_engine import (
    ROLE_ALIASES_FOR_TRENDS, _role_alias_list,
)
from services.ontology import SkillOntology


# ─── Weights (sum = 1.0 for the composite score) ──────────────────────────────
# Weighted Sum Model (WSM / SAW) over 7 normalised criteria. Weights derived by
# AHP (Saaty) from a 7×7 pairwise-comparison matrix that prioritises hard
# blockers (required + seniority + exp ≈ 0.70); CR < 0.01 (« 0.10). Reproducible:
# scripts/derive_weights_ahp.py. Robustness checked by match sensitivity (§3.5.1).

W_REQUIRED   = 0.387  # skill coverage (recency-weighted)
W_PREFERRED  = 0.087
W_EXP        = 0.153
W_SENIORITY  = 0.162  # level compatibility
W_DOMAIN     = 0.129  # industry/domain alignment
W_LOCATION   = 0.041
W_WORK_MODE  = 0.041

_CURRENT_YEAR = datetime.now().year


@dataclass
class OpportunityJD:
    jd_key: str
    title: str
    company: str
    role: Optional[str]
    location: Optional[str]
    posted_date: str
    url: Optional[str]
    salary_min: Optional[int]
    salary_max: Optional[int]
    salary_currency: Optional[str]
    # Enriched fields
    seniority: Optional[str]
    min_exp: Optional[int]
    max_exp: Optional[int]
    work_mode: Optional[str]
    description_summary: Optional[str]
    # Match breakdown
    match_score: float          # 0..1 composite
    skill_required_coverage: float
    skill_preferred_coverage: float
    exp_fit: float
    location_match: bool
    work_mode_match: bool
    matched_skills: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    missing_preferred: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)  # human-readable reasons user can't apply


def _canon(skill: str, ontology: Optional[SkillOntology]) -> str:
    """Lowercase + ontology canonical form (e.g. '.NET Core' -> '.net core' -> 'dotnet')."""
    low = skill.lower().strip()
    if ontology is None:
        return low
    return (ontology.canonical.get(low) or low).lower()


# ─── Fuzzy skill matching ──────────────────────────────────────────────────────

# Words that carry no discriminating meaning by themselves.
# 'apache kafka' and 'kafka' should match; 'apache' alone should NOT.
_VENDOR_WORDS = frozenset({
    "apache", "amazon", "google", "microsoft", "open", "aws", "gcp",
    "azure", "oracle", "ibm", "red", "hat", "cloud", "web",
})


def _sig_tokens(canon: str) -> frozenset[str]:
    """Return the *significant* word tokens of a (already lowercased) canonical skill name.

    Splits on whitespace and punctuation, drops vendor prefix words and tokens
    shorter than 2 chars, so::

        'apache kafka'  -> {'kafka'}
        'kafka streams' -> {'kafka', 'streams'}
        'react.js'      -> {'react', 'js'}
        'ci/cd'         -> {'ci', 'cd'}
    """
    tokens = frozenset(re.split(r'[\s/.,\-]+', canon))
    sig = tokens - _VENDOR_WORDS
    # keep tokens >= 2 chars; fall back to full set if everything got stripped
    long = frozenset(t for t in sig if len(t) >= 2)
    return long or tokens


def _weighted_skill_score(jd_canon: str, cv_weights: dict[str, float]) -> float:
    """Return a 0–1 credit for a JD skill given the CV's weighted skill map.

    - Exact canonical match        → full recency weight of that CV skill.
    - Fuzzy token-subset match     → 90 % of the best matching CV skill weight.
    - No match                     → 0.0
    """
    if jd_canon in cv_weights:
        return cv_weights[jd_canon]

    jd_tok = _sig_tokens(jd_canon)
    best = 0.0
    for cv_skill, weight in cv_weights.items():
        cv_tok = _sig_tokens(cv_skill)
        if len(jd_tok) <= len(cv_tok):
            shorter, longer = jd_tok, cv_tok
        else:
            shorter, longer = cv_tok, jd_tok
        if not shorter:
            continue
        if shorter.issubset(longer) and len(shorter) / max(len(longer), 1) >= 0.5:
            best = max(best, weight * 0.9)
    return best


# Keep backward-compat boolean helper used by find_opportunities
def _skill_in_cv(jd_canon: str, cv_set: set[str]) -> bool:
    return _weighted_skill_score(jd_canon, {s: 1.0 for s in cv_set}) > 0.0


# ─── Recency weight ────────────────────────────────────────────────────────────

def _recency_weight(last_used_year: Optional[int]) -> float:
    """Decay skill weight by how long ago a skill was last used — cho MATCHING.

    Cố ý nhẹ hơn đường recency của Freshness (``CVSkillInput.recency``): ở đây một
    kỹ năng cũ vẫn *phủ được* yêu cầu JD nên chỉ giảm nhẹ; còn Freshness đo độ
    *cập nhật* của CV nên phạt nặng kỹ năng cũ. Hai chủ đích khác nhau → hai đường.
    """
    if last_used_year is None:
        return 0.75  # unknown — give benefit of the doubt
    gap = _CURRENT_YEAR - last_used_year
    if gap <= 0:  return 1.00
    if gap == 1:  return 0.95
    if gap == 2:  return 0.85
    if gap == 3:  return 0.70
    if gap <= 5:  return 0.50
    return 0.25


def build_cv_weights(
    skills_with_recency: list[dict],
    ontology: Optional[SkillOntology],
) -> dict[str, float]:
    """Convert skills_with_recency list → {canonical_skill: recency_weight}."""
    weights: dict[str, float] = {}
    for s in skills_with_recency:
        name = s.get("name")
        if not name or not isinstance(name, str):
            continue
        canon = _canon(name, ontology)
        year = s.get("last_used_year")
        w = _recency_weight(year)
        # Keep the highest weight if a skill appears more than once
        weights[canon] = max(weights.get(canon, 0.0), w)
    return weights


# ─── Seniority compatibility ───────────────────────────────────────────────────

_SENIORITY_LEVEL: dict[str, int] = {
    "intern": 0, "fresher": 1, "junior": 2,
    "mid": 3, "senior": 4, "lead": 5, "principal": 6,
}


def _seniority_match(cv_seniority: Optional[str], jd_seniority: Optional[str]) -> float:
    """Score 0–1 for level compatibility. Missing data → 0.75 (neutral)."""
    if not cv_seniority or not jd_seniority:
        return 0.75
    cv_lvl = _SENIORITY_LEVEL.get(cv_seniority.lower(), 2)
    jd_lvl = _SENIORITY_LEVEL.get(jd_seniority.lower(), 2)
    diff = cv_lvl - jd_lvl
    # Slightly over-qualified is fine; under-qualified is penalised harder
    if diff == 0:   return 1.00
    if diff == 1:   return 0.85   # over by 1 — often acceptable
    if diff == -1:  return 0.60   # under by 1 — stretch role
    if diff >= 2:   return 0.50   # notably over-qualified
    if diff <= -2:  return 0.15   # under-qualified
    return 0.0


# ─── Domain / industry alignment ──────────────────────────────────────────────

_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "fintech": ["payment", "banking", "bank", "finance", "fintech", "momo", "vnpay",
                "zalopay", "tpbank", "vietcombank", "techcombank", "insurance",
                "thanh toán", "tài chính", "ngân hàng"],
    "ecommerce": ["shopee", "lazada", "tiki", "sendo", "tiktok shop", "e-commerce",
                  "ecommerce", "marketplace", "thương mại điện tử", "retail"],
    "logistics": ["giao hàng", "delivery", "logistics", "ahamove", "ghn",
                  "j&t", "viettel post", "vnpost", "vận chuyển", "supply chain"],
    "edtech": ["giáo dục", "education", "e-learning", "edtech", "lms",
               "learning management", "trường học", "university"],
    "healthtech": ["y tế", "hospital", "health", "medical", "clinic",
                   "pharmacy", "bệnh viện", "healthcare"],
    "saas": ["saas", "b2b", "enterprise software", "crm", "erp",
             "cloud solution", "subscription", "platform"],
    "gamedev": ["game", "unity", "gaming", "esport", "game studio", "gameloft"],
    "security": ["cybersecurity", "bảo mật", "soc", "pentest", "infosec"],
    "media": ["media", "news", "báo chí", "streaming", "video", "entertainment"],
}


def _infer_domain(texts: list[str]) -> Optional[str]:
    combined = " ".join((t or "").lower() for t in texts)
    best, best_n = None, 0
    for domain, kws in _DOMAIN_KEYWORDS.items():
        n = sum(1 for kw in kws if kw in combined)
        if n > best_n:
            best_n, best = n, domain
    return best if best_n >= 1 else None


def _domain_alignment(
    cv_job_titles: Optional[list[str]],
    jd_title: Optional[str],
    jd_summary: Optional[str],
) -> float:
    if not cv_job_titles:
        return 0.70  # no CV domain data → neutral
    cv_domain = _infer_domain(cv_job_titles)
    jd_domain = _infer_domain([jd_title or "", jd_summary or ""])
    if not cv_domain or not jd_domain:
        return 0.70  # can't infer → neutral
    return 1.0 if cv_domain == jd_domain else 0.25


# ─── Main scoring function ─────────────────────────────────────────────────────

def score_jd_against_cv(
    jd_fields: dict,
    cv_set: "Union[set[str], dict[str, float]]",
    cv_years: Optional[float],
    cv_location: Optional[str],
    cv_work_set: set[str],
    ontology: Optional[SkillOntology],
    cv_seniority: Optional[str] = None,
    cv_job_titles: Optional[list[str]] = None,
) -> dict:
    """Evaluate a single JD against CV criteria. Returns a dict of match annotations.

    ``cv_set`` can be either:
    - ``set[str]``          — canonical skills (weight=1.0 for all, backward compat)
    - ``dict[str, float]``  — canonical skill → recency weight (preferred)
    """
    # Normalise cv_set → cv_weights dict
    if isinstance(cv_set, dict):
        cv_weights: dict[str, float] = cv_set
    else:
        cv_weights = {s: 1.0 for s in cv_set}

    if cv_years is None and cv_seniority and cv_seniority.lower() in ("fresher", "intern", "junior"):
        cv_years = 0.0

    required_raw = jd_fields.get("skills_required") or []
    preferred_raw = jd_fields.get("skills_preferred") or []
    canonical = jd_fields.get("skills_canonical") or []

    if required_raw:
        required = [s for s in required_raw if isinstance(s, str) and s.strip()]
    else:
        required = [s for s in canonical if isinstance(s, str) and s.strip()]

    preferred = [s for s in (preferred_raw or []) if isinstance(s, str) and s.strip()]

    # Canonicalize maps: canon_form → original (keep original for display)
    req_canon = {_canon(s, ontology): s for s in required}
    pref_canon = {_canon(s, ontology): s for s in preferred if _canon(s, ontology) not in req_canon}

    # Recency-weighted coverage (float sum, not binary count)
    req_scores  = {c: _weighted_skill_score(c, cv_weights) for c in req_canon}
    pref_scores = {c: _weighted_skill_score(c, cv_weights) for c in pref_canon}

    _MATCH_THRESHOLD = 0.3  # score >= this → counts as "matched" for display
    matched      = [orig for c, orig in req_canon.items()  if req_scores[c]  >= _MATCH_THRESHOLD]
    missing_req  = [orig for c, orig in req_canon.items()  if req_scores[c]  <  _MATCH_THRESHOLD]
    matched_pref = [orig for c, orig in pref_canon.items() if pref_scores[c] >= _MATCH_THRESHOLD]
    missing_pref = [orig for c, orig in pref_canon.items() if pref_scores[c] <  _MATCH_THRESHOLD]

    # Weighted coverage (sum of weights / number of required skills)
    required_coverage = (
        sum(req_scores.values()) / max(len(required), 1)
    )
    preferred_coverage = (
        sum(pref_scores.values()) / len(preferred) if preferred else 1.0
    )

    min_exp = jd_fields.get("min_exp")
    max_exp = jd_fields.get("max_exp")
    exp_fit = _exp_fit(cv_years, min_exp, max_exp)

    loc = jd_fields.get("location")
    location_match = _location_match(cv_location, loc)

    work_mode = jd_fields.get("work_mode")
    work_mode_match = _work_mode_match(cv_work_set, work_mode)

    jd_seniority = jd_fields.get("seniority")
    seniority_fit = _seniority_match(cv_seniority, jd_seniority)

    domain_fit = _domain_alignment(
        cv_job_titles,
        jd_fields.get("title"),
        jd_fields.get("description_summary"),
    )

    score = (
        W_REQUIRED  * required_coverage
        + W_PREFERRED * preferred_coverage
        + W_EXP       * exp_fit
        + W_SENIORITY * seniority_fit
        + W_DOMAIN    * domain_fit
        + W_LOCATION  * (1.0 if location_match else 0.0)
        + W_WORK_MODE * (1.0 if work_mode_match else 0.0)
    )

    blockers = _build_blockers(
        missing_req=missing_req, cv_years=cv_years, min_exp=min_exp,
        cv_location=cv_location, jd_location=loc, location_match=location_match,
    )

    return {
        "match_score": round(score, 3),
        "skill_required_coverage": round(required_coverage, 3),
        "skill_preferred_coverage": round(preferred_coverage, 3),
        "exp_fit": round(exp_fit, 3),
        "seniority_fit": round(seniority_fit, 3),
        "domain_fit": round(domain_fit, 3),
        "location_match": location_match,
        "work_mode_match": work_mode_match,
        "matched_skills": matched,
        "missing_required": missing_req,
        "missing_preferred": missing_pref,
        "blockers": blockers,
        "is_valid": len(required) > 0,
    }

def find_opportunities(

    db: Session,
    cv_skills: list[str],
    target_role: Optional[str] = None,
    cv_years: Optional[float] = None,
    cv_location: Optional[str] = None,
    cv_work_modes: Optional[list[str]] = None,
    days: int = 30,                                # nới mặc định 7 → 30 (VN thưa)
    limit: int = 10,
    min_match: float = 0.4,
    ontology: Optional[SkillOntology] = None,      # cho phép pass ontology để canonicalize
) -> tuple[list[OpportunityJD], dict]:
    """Return (top-N JDs, aggregate_insights).

    Improvements vs v2:
    - Canonicalize cả CV và JD skills qua ontology trước khi match (handle '.NET Core' = '.NET').
    - Role filter dùng alias list thay vì strict substring (backend → backend-developer/...).
    - Trả thêm aggregate dict: top missing skills across JDs, total scanned, count passed.
    """
    cv_set = {_canon(s, ontology) for s in cv_skills}
    cv_work_set = {m.lower() for m in (cv_work_modes or [])}
    start = date.today() - timedelta(days=days)

    # Pull broader candidate pool — sort theo posted_date DESC nhưng tăng cap để
    # không miss JD match cao bị đẩy sau LIMIT.
    # Chỉ lấy data từ source thật (itviec/topcv) — loại 'test' seed của unit tests
    # và bất kỳ source không xác định nào.
    sql = """
        SELECT jd_key, title, company, role, location,
               posted_date, url, salary_min, salary_max, salary_currency,
               skills_canonical, skills_required, skills_preferred,
               seniority, min_exp, max_exp, work_mode, description_summary
        FROM jd_raw
        WHERE posted_date >= :start
          AND source IN ('itviec', 'topcv')
        ORDER BY posted_date DESC
        LIMIT 800
    """
    rows = db.execute(text(sql), {"start": start}).fetchall()

    # Role alias matching — JD role có thể là 'backend-developer' khi user chọn 'backend'
    role_aliases = set(_role_alias_list(target_role)) if target_role else set()

    results: list[OpportunityJD] = []
    total_scanned = 0
    missing_skill_counter: Counter[str] = Counter()  # đếm missing skill xuất hiện qua bao nhiêu JD

    for r in rows:
        total_scanned += 1
        jd_fields = {
            "skills_required": r[11],
            "skills_preferred": r[12],
            "skills_canonical": r[10],
            "min_exp": r[14],
            "max_exp": r[15],
            "location": r[4],
            "work_mode": r[16],
        }

        # Role filter: nếu user chọn role → JD.role phải match 1 trong các alias
        # Nếu JD.role NULL → giữ lại (don't penalize crawler missing role)
        if role_aliases and r[3]:
            jd_role_low = r[3].lower()
            if not any(a in jd_role_low for a in role_aliases):
                continue

        eval_result = score_jd_against_cv(
            jd_fields=jd_fields,
            cv_set=cv_set,
            cv_years=cv_years,
            cv_location=cv_location,
            cv_work_set=cv_work_set,
            ontology=ontology,
        )

        if not eval_result["is_valid"]:
            continue

        if eval_result["match_score"] < min_match:
            continue

        # Track missing skills across passing JDs để aggregate insight
        for skill in eval_result["missing_required"]:
            missing_skill_counter[skill] += 1

        results.append(OpportunityJD(
            jd_key=r[0], title=r[1], company=r[2] or "",
            role=r[3], location=r[4],
            posted_date=r[5].isoformat() if r[5] else "",
            url=r[6], salary_min=r[7], salary_max=r[8], salary_currency=r[9],
            seniority=r[13], min_exp=r[14], max_exp=r[15],
            work_mode=r[16], description_summary=r[17],
            match_score=eval_result["match_score"],
            skill_required_coverage=eval_result["skill_required_coverage"],
            skill_preferred_coverage=eval_result["skill_preferred_coverage"],
            exp_fit=eval_result["exp_fit"],
            location_match=eval_result["location_match"],
            work_mode_match=eval_result["work_mode_match"],
            matched_skills=eval_result["matched_skills"],
            missing_required=eval_result["missing_required"],
            missing_preferred=eval_result["missing_preferred"],
            blockers=eval_result["blockers"],
        ))

    results.sort(key=lambda o: (o.match_score, o.posted_date), reverse=True)

    # Build aggregate insights (trên FULL results, không chỉ top-N)
    top_missing = [
        {"skill": skill, "count": cnt, "pct": round(cnt / max(len(results), 1) * 100, 1)}
        for skill, cnt in missing_skill_counter.most_common(8)
    ]
    aggregate = {
        "total_scanned": total_scanned,
        "total_passed": len(results),
        "top_missing_skills": top_missing,
    }
    return results[:limit], aggregate


# ─── Per-dimension fit functions ─────────────────────────────────────────────


def _exp_fit(cv_years: Optional[float], min_exp: Optional[int], max_exp: Optional[int]) -> float:
    """1.0 when CV experience is inside the JD's range, falling off linearly
    outside it. When JD doesn't state a range we return 1.0 (no signal)."""
    if cv_years is None or (min_exp is None and max_exp is None):
        return 1.0
    cv = float(cv_years)
    lo = float(min_exp) if min_exp is not None else 0.0
    hi = float(max_exp) if max_exp is not None else max(lo + 4, lo)
    if lo <= cv <= hi:
        return 1.0
    if cv < lo:
        gap = lo - cv
        # Tolerate up to 2-year gap — degrades linearly to 0 across that window.
        return max(0.0, 1.0 - gap / 2.0)
    # Over-qualified: less harsh penalty; still ranks above blockers.
    over = cv - hi
    return max(0.3, 1.0 - over / 5.0)


_LOCATION_ALIASES = {
    "hcm": "ho chi minh",
    "tphcm": "ho chi minh",
    "tp hcm": "ho chi minh",
    "tp.hcm": "ho chi minh",
    "tp. hcm": "ho chi minh",
    "saigon": "ho chi minh",
    "sài gòn": "ho chi minh",
    "hn": "ha noi",
    "hà nội": "ha noi",
    "hanoi": "ha noi",
    "dn": "da nang",
    "đà nẵng": "da nang",
    "danang": "da nang",
}


def _canonical_location(loc: str) -> str:
    norm = loc.strip().lower()
    return _LOCATION_ALIASES.get(norm, norm)


def _location_match(cv_location: Optional[str], jd_location: Optional[str]) -> bool:
    if not cv_location:
        return True  # user hasn't specified — don't penalize
    if not jd_location:
        return False
    cv_norm = _canonical_location(cv_location)
    jd_norm = _canonical_location(jd_location)
    if not cv_norm or not jd_norm:
        return False
    return cv_norm in jd_norm or jd_norm in cv_norm


def _work_mode_match(cv_modes: set[str], jd_mode: Optional[str]) -> bool:
    if not cv_modes:
        return True
    if not jd_mode:
        return False
    return jd_mode.lower() in cv_modes


def _build_blockers(*, missing_req, cv_years, min_exp, cv_location, jd_location, location_match) -> list[str]:
    out: list[str] = []
    if missing_req:
        out.append(f"Thiếu {len(missing_req)} skill yêu cầu: {', '.join(missing_req)}")
    if cv_years is not None and min_exp is not None and float(cv_years) + 0.5 < float(min_exp):
        out.append(f"Cần {min_exp}+ năm exp, bạn có {cv_years:g}")
    if not location_match and cv_location and jd_location:
        out.append(f"Khác địa điểm: bạn ở {cv_location}, JD ở {jd_location}")
    return out
