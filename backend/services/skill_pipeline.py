"""Skill-learning pipeline: pull JDs from jd_raw → LLM grounded extraction →
2-layer verify (grounding) → normalize against the DB ontology → store clean
extractions; unresolved surfaces accumulate in the candidate staging pool.

LLM goes through shared.groq_pool.groq_post (key rotation + 429 handling).
"""
import logging
from collections import defaultdict
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from models.database import SkillOntologyDB, SkillAliasDB, SkillCandidateDB, SkillJdExtractionDB
from services.skill_norm import ws, norm_surface, is_vietnamese
from shared.groq_pool import groq_post
from shared.llm_access import set_allow_openai

logger = logging.getLogger(__name__)

PROMPT = """Extract skills from this IT job description (may be Vietnamese).
For EACH skill return {{"name": ..., "surface": ..., "type": ..., "evidence": ...}}:
- name: the canonical ENGLISH skill name (e.g. Machine Learning, PostgreSQL, Docker)
- surface: the SHORTEST exact term AS WRITTEN in the description (copy verbatim,
  may be Vietnamese e.g. "học máy") — the term itself, NOT the whole sentence
- type: tech | language | soft | methodology | certification
- evidence: the exact sentence (verbatim) where it appears
Only skills explicitly present. Do not invent. If you cannot copy an exact surface, skip it.
Return ONLY JSON: {{"skills": [{{"name": "...", "surface": "...", "type": "...", "evidence": "..."}}]}}

JOB TITLE: {title}
DESCRIPTION:
\"\"\"
{desc}
\"\"\""""


def _load_vocab(db):
    canon = {}   # lower(canonical) -> canonical
    for (c,) in db.query(SkillOntologyDB.canonical).all():
        canon[c.lower()] = c
    alias = {}   # lower(alias) -> canonical
    for a, c in db.query(SkillAliasDB.alias, SkillAliasDB.canonical).all():
        alias[a.lower()] = c
    return canon, alias


def _resolve(name, surface, canon, alias):
    """Map an extracted (name, surface) to a known canonical, or None if new."""
    for cand in (name, surface, norm_surface(surface), norm_surface(name)):
        k = (cand or "").strip().lower()
        if not k:
            continue
        if k in alias:
            return alias[k]
        if k in canon:
            return canon[k]
    return None


def _extract_one(title, desc):
    # groq_post already parses the model's JSON content and returns that dict.
    resp = groq_post(
        [{"role": "system", "content": "You output only valid JSON."},
         {"role": "user", "content": PROMPT.format(title=title or "", desc=(desc or "")[:3500])}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    if not isinstance(resp, dict):
        return None
    skills = resp.get("skills")
    return skills if isinstance(skills, list) else None


def _fetch_jds(db, n, lang, only_new=True):
    # only_new: skip JDs already in skill_jd_extraction so a backfill makes
    # progress across runs (resumable, no wasted LLM calls on duplicates).
    where_new = (
        "AND NOT EXISTS (SELECT 1 FROM skill_jd_extraction e WHERE e.jd_key = j.jd_key)"
        if only_new else ""
    )
    rows = db.execute(text(f"""
        SELECT jd_key, title, description FROM jd_raw j
        WHERE description IS NOT NULL AND length(description) > 200
        {where_new}
        ORDER BY random() LIMIT :lim
    """), {"lim": n * 4 if lang in ("vi", "en") else n}).mappings().all()
    if lang == "vi":
        rows = [r for r in rows if _vn_ratio(r["description"]) > 0.06]
    elif lang == "en":
        rows = [r for r in rows if _vn_ratio(r["description"]) == 0.0]
    return rows[:n]


def _vn_ratio(s):
    from services.skill_norm import VN_CHARS
    s = s or ""
    return sum(c in VN_CHARS for c in s) / max(len(s), 1)


def run_extract_batch(db, n=20, lang="any", only_new=True):
    # Admin-only batch job (called from the require_admin admin router) — may
    # use the paid OpenAI provider.
    set_allow_openai(True)
    canon, alias = _load_vocab(db)
    jds = _fetch_jds(db, n, lang, only_new=only_new)

    cand_acc = {}   # surface_norm.lower() -> accumulator
    n_jd = n_skill = n_resolved = n_staged = n_fail = 0

    for r in jds:
        skills = _extract_one(r["title"], r["description"])
        if skills is None:
            n_fail += 1
            continue
        n_jd += 1
        desc_ws = ws(r["description"])
        for it in skills:
            if not isinstance(it, dict):
                continue
            name = (it.get("name") or "").strip()
            surface = (it.get("surface") or "").strip()
            stype = (it.get("type") or "tech").strip().lower()
            evidence = (it.get("evidence") or "").strip()[:480]
            if not name or not surface:
                continue
            # layer 1: grounding — the surface must really appear in the JD
            if ws(surface) not in desc_ws:
                continue
            n_skill += 1
            resolved = _resolve(name, surface, canon, alias)
            if resolved:
                n_resolved += 1
                _store_extraction(db, r["jd_key"], resolved, stype, surface, evidence, in_ont=1)
            else:
                n_staged += 1
                _store_extraction(db, r["jd_key"], name, stype, surface, evidence, in_ont=0)
                _acc_candidate(cand_acc, surface, name, stype, evidence, r["jd_key"])
    db.commit()

    n_cand = _persist_candidates(db, cand_acc)
    return {
        "jds_processed": n_jd, "fails": n_fail, "skills_extracted": n_skill,
        "resolved_in_ontology": n_resolved, "staged_new": n_staged,
        "candidates_touched": n_cand,
    }


def _store_extraction(db, jd_key, canonical, stype, surface, evidence, in_ont):
    db.execute(
        pg_insert(SkillJdExtractionDB).values(
            jd_key=jd_key, canonical=canonical[:158], skill_type=stype,
            surface=surface[:218], evidence=evidence, verified=1, in_ontology=in_ont,
        ).on_conflict_do_nothing(index_elements=["jd_key", "canonical"])
    )


def _acc_candidate(acc, surface, name, stype, evidence, jd_key):
    key = norm_surface(surface).lower()
    if not key:
        return
    a = acc.get(key)
    if a is None:
        a = acc[key] = {
            "surface": norm_surface(surface), "votes": defaultdict(int),
            "type": stype, "evidence": evidence, "jd_keys": set(),
            "lang": "vi" if is_vietnamese(surface) else "en",
        }
    a["votes"][name] += 1
    a["jd_keys"].add(jd_key)


def _persist_candidates(db, acc):
    n = 0
    for key, a in acc.items():
        votes_new = dict(a["votes"])
        jd_new = list(a["jd_keys"])
        existing = db.query(SkillCandidateDB).filter(SkillCandidateDB.surface_norm == key).one_or_none()
        if existing:
            votes = dict(existing.canonical_votes or {})
            for k, v in votes_new.items():
                votes[k] = votes.get(k, 0) + v
            jd_keys = list(set((existing.jd_keys or []) + jd_new))
        else:
            votes = votes_new
            jd_keys = jd_new
        total = sum(votes.values()) or 1
        top_canon = max(votes, key=votes.get)
        consistency = votes[top_canon] / total
        vals = dict(
            surface=a["surface"][:218], surface_norm=key, proposed_canonical=top_canon[:126],
            proposed_type=a["type"], lang=a["lang"], freq=len(jd_keys),
            canonical_votes=votes, consistency=consistency,
            example_evidence=a["evidence"], jd_keys=jd_keys[:20],
            decision="pending", updated_at=datetime.utcnow(),
        )
        db.execute(
            pg_insert(SkillCandidateDB).values(**vals)
            .on_conflict_do_update(index_elements=["surface_norm"], set_=vals)
        )
        n += 1
    db.commit()
    return n
