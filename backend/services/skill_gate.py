"""Approval gate (funnel) for candidate skills.

Stacks cheap automatic filters so a human only reviews the gray zone:
  - frequency  : how many distinct JDs produced the (surface→canonical) pair
  - consistency: did the LLM map the surface to the SAME canonical each time
  - shape      : is the surface a short term, not a descriptive phrase
Routing: auto_accept (promote) / gray (human) / reject.
"""
import logging
from datetime import datetime

from sqlalchemy.dialects.postgresql import insert as pg_insert

from models.database import SkillOntologyDB, SkillAliasDB, SkillCandidateDB, SkillJdExtractionDB
from services.skill_norm import shape_ok, norm_surface, VALID_TYPES

logger = logging.getLogger(__name__)


def classify(c, auto_freq=3, auto_consistency=0.8, gray_freq=2):
    """Return (decision, score) for a candidate row.

    Buckets: auto_accept (promote) / gray (human) / reject (junk) / defer
    (clean but not enough support yet — keep pending, accumulate more JDs).
    """
    cons = c.consistency or 0
    score = 0.6 * min(c.freq / max(auto_freq, 1), 1.0) + 0.4 * cons
    if not shape_ok(c.surface):
        return "reject", round(score, 3)            # descriptive phrase / junk shape
    if c.freq >= auto_freq and cons >= auto_consistency:
        return "auto_accept", round(score, 3)
    if c.freq >= gray_freq and cons >= 0.5:
        return "gray", round(score, 3)
    if c.freq >= gray_freq and cons < 0.5:
        return "reject", round(score, 3)            # seen enough yet inconsistent mapping
    return "defer", round(score, 3)                 # clean but low support → wait


def auto_gate(db, auto_freq=3, auto_consistency=0.8, gray_freq=2):
    pend = db.query(SkillCandidateDB).filter(SkillCandidateDB.decision == "pending").all()
    counts = {"auto_accept": 0, "gray": 0, "reject": 0, "defer": 0}
    for c in pend:
        decision, score = classify(c, auto_freq, auto_consistency, gray_freq)
        c.score = score
        if decision == "auto_accept":
            _promote_row(db, c, approver="auto")
            counts["auto_accept"] += 1
        elif decision == "defer":
            counts["defer"] += 1            # stay pending — accumulate more JDs
        else:
            c.decision = decision
            counts[decision] += 1
    db.commit()
    return counts


def promote(db, candidate_id, approver="human"):
    c = db.query(SkillCandidateDB).get(candidate_id)
    if not c:
        return {"error": "candidate not found"}
    _promote_row(db, c, approver=approver)
    db.commit()
    return {"promoted": c.proposed_canonical, "alias": c.surface_norm, "lang": c.lang}


def reject(db, candidate_id):
    c = db.query(SkillCandidateDB).get(candidate_id)
    if not c:
        return {"error": "candidate not found"}
    c.decision = "rejected"
    db.commit()
    return {"rejected": c.surface_norm}


def _promote_row(db, c, approver):
    canonical = (c.proposed_canonical or "").strip()
    if not canonical:
        c.decision = "rejected"
        return
    stype = c.proposed_type if c.proposed_type in VALID_TYPES else "tech"
    # 1. ensure canonical exists in the ontology (no-op if already there)
    db.execute(
        pg_insert(SkillOntologyDB).values(
            canonical=canonical, skill_type=stype, status="learned", source="llm", version_added=2,
        ).on_conflict_do_nothing(index_elements=["canonical"])
    )
    # 2. register the surface as an alias of that canonical
    alias = norm_surface(c.surface).lower()
    db.execute(
        pg_insert(SkillAliasDB).values(
            alias=alias, canonical=canonical, lang=c.lang, freq=c.freq, status="learned",
        ).on_conflict_do_nothing(index_elements=["alias", "canonical"])
    )
    # 3. reconcile staged extractions that used this surface's proposed name
    db.query(SkillJdExtractionDB).filter(
        SkillJdExtractionDB.canonical == canonical,
        SkillJdExtractionDB.in_ontology == 0,
    ).update({"in_ontology": 1}, synchronize_session=False)
    c.decision = "approved"
    c.updated_at = datetime.utcnow()
