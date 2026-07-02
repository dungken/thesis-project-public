"""JD Data Quality Scoring + LLM Re-parse Pipeline.

Vấn đề: crawler đưa về jd_raw với nhiều field NULL/sai (salary, exp_level,
description_summary, degree_required…). Parser cũ dùng regex (rule-v1) chỉ
lấy được một phần.

Giải pháp 2 bước:
  1. quality_score()  — tính điểm chất lượng 0-100 cho từng JD, không gọi LLM.
  2. run_clean_batch() — dùng LLM điền lại các field còn thiếu, ghi
     parse_version='llm-v1' để biết đã xử lý.

Tích hợp với groq_pool (key rotation + 429 handling) giống skill_pipeline.
"""
import logging
from datetime import datetime
from typing import Optional

from sqlalchemy import text

from shared.groq_pool import groq_post
from shared.llm_access import set_allow_openai
from services.skill_norm import ws, VALID_TYPES
from services.skill_pipeline import (
    _load_vocab, _resolve, _store_extraction, _acc_candidate, _persist_candidates,
)

logger = logging.getLogger(__name__)

# ── Trọng số tính quality score (tổng = 100) ──────────────────────────────────
WEIGHTS = {
    "salary":      20,   # salary_min hoặc salary_max có giá trị
    "skills":      20,   # skills_canonical không rỗng
    "seniority":   15,   # seniority có giá trị
    "work_mode":   10,   # work_mode có giá trị
    "exp":         10,   # min_exp có giá trị
    "summary":     10,   # description_summary khác NULL và khác đầu description
    "degree":       5,   # degree_required có giá trị
    "location":     5,   # location có giá trị
    "company":      5,   # company có giá trị
}

CLEAN_THRESHOLD = 70   # score >= CLEAN_THRESHOLD → coi là đủ tốt, không cần re-parse


# ── LLM prompt ────────────────────────────────────────────────────────────────
CLEAN_PROMPT = """Analyse this IT job description and extract structured metadata.
Return ONLY valid JSON with exactly these keys (use null if cannot determine):

{{
  "salary_min": {{"value": <integer in the ORIGINAL currency as stated, or null>, "evidence": <verbatim quote from JD or null>}},
  "salary_max": {{"value": <integer in the ORIGINAL currency, or null>, "evidence": <verbatim quote or null>}},
  "salary_currency": {{"value": <"USD"|"VND"|null>, "evidence": <verbatim quote or null>}},
  "salary_note": <short note e.g. "Lương NET 4-15tr" or null>,
  "seniority": {{"value": <"intern"|"junior"|"mid"|"senior"|"lead"|"manager"|null>, "evidence": <verbatim quote or null>}},
  "exp_level": {{"value": <"entry"|"mid"|"senior"|"lead"|null>, "evidence": <verbatim quote or null>}},
  "work_mode": {{"value": <"onsite"|"hybrid"|"remote"|null>, "evidence": <verbatim quote or null>}},
  "min_exp": {{"value": <integer years or null>, "evidence": <verbatim quote or null>}},
  "max_exp": {{"value": <integer years or null>, "evidence": <verbatim quote or null>}},
  "degree_required": {{"value": <"High School"|"Associate"|"Bachelor"|"Master"|"PhD"|null>, "evidence": <verbatim quote or null>}},
  "description_summary": <2-3 sentence English summary of the role and main requirements>,
  "skills": [{{"name": <canonical skill name>, "type": <"tech"|"language"|"soft"|"methodology"|"certification">, "required": <true if must-have, false if nice-to-have>, "evidence": <verbatim phrase from the JD that mentions this skill, or null>}}]
}}

Rules:
- EVIDENCE: for every field shaped {{"value","evidence"}}, COPY the exact phrase from the JOB TITLE or DESCRIPTION that proves the value, character-for-character. If value is null OR no literal phrase exists, evidence=null. NEVER fabricate or paraphrase a quote.
- STRICT RULE: DO NOT GUESS OR INVENT NUMBERS. If a specific number or range is not explicitly stated in the text, you MUST return null.
- salary: "Competitive salary", "Negotiable", "Thỏa thuận" → null. Only extract explicit numbers. Keep the ORIGINAL currency — DO NOT convert. Expand Vietnamese units: "triệu"/"tr" = ×1,000,000, "k"/"nghìn" = ×1,000. Examples: "Lương NET 4-15tr" → salary_min=4000000, salary_max=15000000, salary_currency="VND"; "$1,000-1,800" → salary_min=1000, salary_max=1800, salary_currency="USD".
- min_exp/max_exp: Extract exact numbers from phrases like "X years of experience" or "X năm kinh nghiệm". If not explicitly stated, return null.
- seniority: infer from title + content if not explicit.
- description_summary: must be English, 2-3 sentences, capture role purpose + key skills.
- skills: canonical English names (e.g. "PostgreSQL" not "PGSQL"), no duplicates. Set "type" correctly: tech (tools/langs/frameworks), language (spoken: English/Japanese...), soft (teamwork/communication...), methodology (Agile/Scrum/testing...), certification (AWS Certified/PMP/TOEIC...). Copy a VERBATIM evidence phrase (or null).
- Return ONLY the JSON object, no markdown, no explanation.

JOB TITLE: {title}
DESCRIPTION:
\"\"\"{desc}\"\"\"
"""


def quality_score(row: dict) -> int:
    """Tính điểm chất lượng 0-100 cho 1 JD (dict hoặc row mapping)."""
    score = 0

    # salary
    if row.get("salary_min") or row.get("salary_max"):
        score += WEIGHTS["salary"]

    # skills
    skills = row.get("skills_canonical") or []
    if isinstance(skills, list) and len(skills) > 0:
        score += WEIGHTS["skills"]
    elif isinstance(skills, str) and skills not in ("[]", "null", ""):
        score += WEIGHTS["skills"]

    # seniority
    if row.get("seniority"):
        score += WEIGHTS["seniority"]

    # work_mode
    if row.get("work_mode"):
        score += WEIGHTS["work_mode"]

    # exp
    if row.get("min_exp") is not None:
        score += WEIGHTS["exp"]

    # summary — phải khác NULL và không phải copy đầu description
    summary = (row.get("description_summary") or "").strip()
    desc_start = (row.get("description") or "")[:80].strip()
    if summary and not summary.startswith(desc_start[:40]):
        score += WEIGHTS["summary"]

    # degree
    if row.get("degree_required"):
        score += WEIGHTS["degree"]

    # location
    if row.get("location"):
        score += WEIGHTS["location"]

    # company
    if row.get("company"):
        score += WEIGHTS["company"]

    return score


def _fetch_dirty_jds(db, n: int, min_score: Optional[int] = None):
    """Lấy n JD chưa được LLM re-parse (parse_version != 'llm-v1') hoặc score thấp."""
    threshold = min_score if min_score is not None else CLEAN_THRESHOLD
    rows = db.execute(text("""
        SELECT jd_key, title, description, url,
               company, location,
               salary_min, salary_max, salary_currency,
               seniority, exp_level, work_mode,
               min_exp, max_exp, degree_required,
               skills_canonical, description_summary,
               parse_version
        FROM jd_raw
        WHERE description IS NOT NULL
          AND length(description) > 200
          AND (parse_version IS NULL OR parse_version != 'llm-v1')
        ORDER BY random()
        LIMIT :lim
    """), {"lim": n * 3}).mappings().all()

    # Lọc theo quality score
    dirty = [r for r in rows if quality_score(dict(r)) < threshold]
    return dirty[:n]


_INLINE_FIELDS = ["salary_min", "salary_max", "salary_currency", "seniority",
                  "exp_level", "work_mode", "min_exp", "max_exp", "degree_required"]


def _flatten(p: dict) -> dict:
    """Convert inline {value,evidence} per field back to the legacy shape the
    frontend + _apply_update already use: flat scalar fields + an `evidences`
    map. Inline is used in the prompt because the 8B model only emits evidence
    reliably when it sits next to the value."""
    def ve(k):
        o = p.get(k)
        if isinstance(o, dict):
            return o.get("value"), o.get("evidence")
        return o, None  # tolerate a model that returned a bare scalar

    out = {}
    for k in _INLINE_FIELDS:
        out[k], _ = ve(k)
    out["salary_note"] = p.get("salary_note")
    out["description_summary"] = p.get("description_summary")
    # skills: new shape = [{name, required, evidence}] → derive legacy string lists
    # + a detail list (name+evidence) for the ontology gate. Fall back to old shape.
    skills = p.get("skills")
    if isinstance(skills, list):
        objs = [s for s in skills if isinstance(s, dict) and (s.get("name") or "").strip()]
        out["skills_required"] = [s["name"] for s in objs if s.get("required")]
        out["skills_preferred"] = [s["name"] for s in objs if not s.get("required")]
        out["skills_detail"] = [{"name": s["name"], "type": s.get("type"), "evidence": s.get("evidence")} for s in objs]
    else:
        out["skills_required"] = p.get("skills_required")
        out["skills_preferred"] = p.get("skills_preferred")
        out["skills_detail"] = [{"name": n, "type": None, "evidence": None}
                                for n in ((p.get("skills_required") or []) + (p.get("skills_preferred") or []))
                                if isinstance(n, str)]

    sal_ev = ve("salary_min")[1] or ve("salary_max")[1] or ve("salary_currency")[1]
    exp_ev = ve("min_exp")[1] or ve("max_exp")[1] or ve("exp_level")[1]
    out["evidences"] = {
        "salary": sal_ev,
        "seniority": ve("seniority")[1],
        "exp": exp_ev,
        "work_mode": ve("work_mode")[1],
        "degree": ve("degree_required")[1],
    }
    return out


def _call_llm(title: str, desc: str) -> Optional[dict]:
    """Gọi LLM, trả về dict đã parse (đã flatten về shape cũ) hoặc None nếu lỗi."""
    # Admin-only JD cleaning (called from the require_admin admin router) — may
    # use the paid OpenAI provider.
    set_allow_openai(True)
    resp = groq_post(
        [
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": CLEAN_PROMPT.format(
                title=title or "",
                desc=(desc or "")[:4000],
            )},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    if not isinstance(resp, dict):
        return None
    return _flatten(resp)


def _apply_update(db, jd_key: str, parsed: dict):
    """Cập nhật jd_raw với các field LLM trả về (chỉ field có giá trị)."""
    sets = []
    params: dict = {"jd_key": jd_key, "parsed_at": datetime.utcnow()}

    def _set(col: str, val):
        if val is not None:
            sets.append(f"{col} = :{col}")
            params[col] = val

    _set("salary_min",          parsed.get("salary_min"))
    _set("salary_max",          parsed.get("salary_max"))
    _set("salary_currency",     parsed.get("salary_currency"))
    _set("seniority",           parsed.get("seniority"))
    _set("exp_level",           parsed.get("exp_level"))
    _set("work_mode",           parsed.get("work_mode"))
    _set("min_exp",             parsed.get("min_exp"))
    _set("max_exp",             parsed.get("max_exp"))
    _set("degree_required",     parsed.get("degree_required"))
    _set("description_summary", parsed.get("description_summary"))

    # skills_required / skills_preferred — chỉ update nếu có giá trị và dài hơn cũ
    sr = parsed.get("skills_required")
    sp = parsed.get("skills_preferred")
    if isinstance(sr, list) and sr:
        import json
        sets.append("skills_required = :skills_required")
        params["skills_required"] = json.dumps(sr)
    if isinstance(sp, list) and sp:
        import json
        sets.append("skills_preferred = :skills_preferred")
        params["skills_preferred"] = json.dumps(sp)

    if not sets:
        return

    sets.append("parse_version = 'llm-v1'")
    sets.append("parsed_at = :parsed_at")

    db.execute(
        text(f"UPDATE jd_raw SET {', '.join(sets)} WHERE jd_key = :jd_key"),
        params,
    )


# ── Evidence-first verification + status (redesign Phase 1) ───────────────────

FIELD_EV = {  # jd_raw field -> key in parsed["evidences"]
    "salary_min": "salary", "salary_max": "salary", "salary_currency": "salary",
    "seniority": "seniority", "exp_level": "seniority",
    "min_exp": "exp", "max_exp": "exp",
    "work_mode": "work_mode",
    "degree_required": "degree",
}

# (Trước đây khoá salary vào crawler, nhưng crawler cũng sai salary (vd 7-15tr khi
# JD ghi 4-15tr). Nên để salary đi luồng thường: evidence + conflict → người chọn.)
CRAWLER_FIELDS: set[str] = set()


def _nv(v):
    """Normalize for comparison: None/''/'null' -> None; numeric -> int; else lower str."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip()
    if not s or s.lower() in ("null", "none", "n/a"):
        return None
    if s.replace(",", "").replace(".", "").isdigit():
        return int(s.replace(",", "").replace(".", ""))
    return s.lower()


def _cmp(proposed, original):
    p, o = _nv(proposed), _nv(original)
    if p is None and o is None:
        return "none"
    if p is None:
        return "missing"
    if o is None:
        return "new"
    return "same" if p == o else "conflict"


def _field_status(proposed, grounded, has_ev, cmp):
    if _nv(proposed) is None:
        return "missing"                 # field genuinely absent — not an error
    if has_ev and not grounded:
        return "unverified"              # value's quote isn't in the JD → likely hallucinated
    return {"new": "enrich", "same": "confirmed", "conflict": "review", "none": "missing"}.get(cmp, "review")


def build_field_status(r, parsed, desc):
    """Per-field row: original vs proposed + is the evidence quote real (grounded) + status."""
    evid = parsed.get("evidences") or {}
    desc_ws = ws(desc)
    out = []
    for field, evkey in FIELD_EV.items():
        proposed = parsed.get(field)
        original = r.get(field)
        ev = (evid.get(evkey) or "") if evkey else ""
        has_ev = evkey is not None
        grounded = bool(ev) and ws(ev) in desc_ws
        status = ("crawler" if field in CRAWLER_FIELDS
                  else _field_status(proposed, grounded, has_ev, _cmp(proposed, original)))
        out.append({
            "field": field, "original": original, "proposed": proposed,
            "evidence": ev, "grounded": grounded, "status": status,
        })
    return out


def route_skills_to_gate(db, jd_key, desc, parsed, canon, alias, cand_acc):
    """Feed this JD's LLM skills into the ontology candidate gate — the bridge
    that merges field-cleaning with ontology learning. Stores the per-skill
    evidence (ground-checked against the JD; kept only if it really appears)."""
    detail = parsed.get("skills_detail") or [
        {"name": n, "evidence": None}
        for n in ((parsed.get("skills_required") or []) + (parsed.get("skills_preferred") or []))
        if isinstance(n, str)
    ]
    desc_ws = ws(desc or "")
    
    resolved_tech_skills = []
    
    for sk in detail:
        name = (sk.get("name") or "").strip()
        if not name:
            continue
        stype = sk.get("type") if sk.get("type") in VALID_TYPES else "tech"
        ev = (sk.get("evidence") or "").strip()
        ev_store = ev[:300] if (ev and ws(ev) in desc_ws) else ""   # keep only grounded evidence
        resolved = _resolve(name, name, canon, alias)
        final_name = resolved or name
        
        if stype in ("tech", "methodology"):
            resolved_tech_skills.append(final_name)
            
        _store_extraction(db, jd_key, final_name, stype, name, ev_store, in_ont=1 if resolved else 0)
        if not resolved:
            _acc_candidate(cand_acc, name, name, stype, ev_store, jd_key)

    import json
    if resolved_tech_skills:
        db.execute(text("UPDATE jd_raw SET skills_canonical = :sc WHERE jd_key = :k"), 
                   {"sc": json.dumps(list(set(resolved_tech_skills))), "k": jd_key})


def preview_clean_batch(db, n: int = 10, score_threshold: int = CLEAN_THRESHOLD) -> dict:
    """
    Lấy n JD dirty → LLM re-parse → Trả về kết quả (KHÔNG LƯU DB).
    """
    rows = _fetch_dirty_jds(db, n, min_score=score_threshold)
    if not rows:
        return {"items": [], "fails": 0, "message": "Không còn JD cần clean"}

    items = []
    n_fail = 0
    for r in rows:
        parsed = _call_llm(r["title"], r["description"])
        if parsed is None:
            n_fail += 1
            logger.warning("LLM fail for jd_key=%s. Pool exhausted, aborting batch.", r["jd_key"])
            break
        
        item = {
            "jd_key": r["jd_key"],
            "title": r["title"],
            "company": r["company"],
            "url": r.get("url"),
            "full_description": r.get("description") or "",
            "quality_score": quality_score(dict(r)),
            "original": {
                "salary_min": r.get("salary_min"),
                "salary_max": r.get("salary_max"),
                "seniority": r.get("seniority"),
                "exp_level": r.get("exp_level"),
                "work_mode": r.get("work_mode"),
                "min_exp": r.get("min_exp"),
                "description_summary": r.get("description_summary"),
                "skills_canonical": r.get("skills_canonical"),
            },
            "parsed": parsed,
            # evidence-first verification: per-field status (✓confirmed/🆕enrich/⚠review/✗unverified)
            "field_status": build_field_status(
                dict(r), parsed, f"{r.get('title') or ''}\n{r.get('description') or ''}"),
        }
        items.append(item)

    return {
        "items": items,
        "fails": n_fail,
    }


def approve_clean_batch(db, staged_jds: list) -> dict:
    """
    Nhận mảng các JD đã duyệt, lưu vào DB.
    Mỗi item trong mảng staged_jds cần có jd_key và obj parsed.
    """
    n_cleaned = n_fail = 0
    canon, alias = _load_vocab(db)        # for routing skills into the ontology gate
    cand_acc: dict = {}
    for jd in staged_jds:
        jd_key = jd.get("jd_key")
        parsed = jd.get("parsed")
        if not jd_key or not parsed:
            continue

        try:
            _apply_update(db, jd_key, parsed)
            route_skills_to_gate(db, jd_key, jd.get("full_description") or "", parsed, canon, alias, cand_acc)
            n_cleaned += 1
        except Exception as e:
            logger.error("DB update fail jd_key=%s: %s", jd_key, e)
            n_fail += 1

    db.commit()
    n_cand = _persist_candidates(db, cand_acc)   # stage new skills for the gate
    return {
        "jds_cleaned": n_cleaned,
        "fails": n_fail,
        "skill_candidates_touched": n_cand,
    }


SAVEABLE_FIELDS = {
    "salary_min", "salary_max", "salary_currency", "seniority", "exp_level",
    "work_mode", "min_exp", "max_exp", "degree_required",
}


def update_jd_field(db, jd_key: str, field: str, value) -> dict:
    """Save ONE field's value to jd_raw (human picked 'dùng Mới' on a conflict)."""
    if field not in SAVEABLE_FIELDS or not jd_key:
        return {"error": f"field '{field}' không cho sửa"}
    db.execute(
        text(f"UPDATE jd_raw SET {field} = :v, parse_version = 'llm-v1', parsed_at = :t WHERE jd_key = :k"),
        {"v": value, "t": datetime.utcnow(), "k": jd_key},
    )
    db.commit()
    return {"saved": field, "value": value, "jd_key": jd_key}


def evaluate_and_save(db, n: int = 20, threshold: int = CLEAN_THRESHOLD) -> dict:
    """UNIFIED evaluate (one LLM call per JD): clean fields + extract skills, then
      - AUTO-save grounded fields (status confirmed/enrich) into jd_raw,
      - route skills into the ontology candidate gate,
      - count JDs that still have conflict/unverified fields (use Preview for those).
    Resumable: evaluated JDs are stamped parse_version='llm-v1' so they aren't redone.
    Returns jds_processed (for the UI backfill loop) + breakdown."""
    rows = _fetch_dirty_jds(db, n, min_score=threshold)
    canon, alias = _load_vocab(db)
    cand_acc: dict = {}
    items = []          # per-JD detail of THIS batch (for the UI result panel)
    n_jd = n_fail = n_fields = n_review = 0
    for r in rows:
        parsed = _call_llm(r["title"], r["description"])
        if parsed is None:
            n_fail += 1
            logger.warning("LLM fail for jd_key=%s. Pool exhausted, aborting batch.", r["jd_key"])
            break
        n_jd += 1
        fstatus = build_field_status(
            dict(r), parsed, f"{r.get('title') or ''}\n{r.get('description') or ''}")
        items.append({
            "jd_key": r["jd_key"], "title": r["title"], "company": r.get("company"),
            "url": r.get("url"), "quality_score": quality_score(dict(r)),
            "full_description": r.get("description") or "",
            "field_status": fstatus, "skills": parsed.get("skills_detail") or [],
            # toàn bộ cột jd_raw (trừ description) — để xem full giá trị DB
            "db_row": {k: v for k, v in dict(r).items() if k != "description"},
        })
        # Auto-save every GROUNDED field: confirmed + enrich + review. 'review' =
        # grounded conflict (Cũ≠Mới) — the LLM value has real evidence and is
        # usually more correct than the crawler's rule/JSON-LD parse, so it wins
        # (labeled "đã lưu (đè cũ)" for audit). Only 'unverified' (no real
        # evidence) keeps the old value (+ a manual "dùng Mới" button in the card).
        safe = [f["field"] for f in fstatus if f["status"] in ("confirmed", "enrich", "review")]
        if safe:
            filtered = {k: parsed.get(k) for k in safe}
            filtered["description_summary"] = parsed.get("description_summary")
            filtered["skills_required"] = parsed.get("skills_required")
            filtered["skills_preferred"] = parsed.get("skills_preferred")
            _apply_update(db, r["jd_key"], filtered)
            n_fields += len(safe)
        else:
            db.execute(text("UPDATE jd_raw SET parse_version='llm-v1', parsed_at=:t WHERE jd_key=:k"),
                       {"t": datetime.utcnow(), "k": r["jd_key"]})
        route_skills_to_gate(db, r["jd_key"], r["description"], parsed, canon, alias, cand_acc)
        if any(f["status"] == "unverified" for f in fstatus):
            n_review += 1
    db.commit()
    n_cand = _persist_candidates(db, cand_acc)
    return {"jds_processed": n_jd, "fails": n_fail, "fields_saved": n_fields,
            "needs_review": n_review, "candidates_touched": n_cand, "items": items}


def get_quality_stats(db) -> dict:
    """Thống kê nhanh chất lượng toàn bộ jd_raw (không gọi LLM)."""
    rows = db.execute(text("""
        SELECT jd_key, title, description,
               company, location,
               salary_min, salary_max, salary_currency,
               seniority, exp_level, work_mode,
               min_exp, max_exp, degree_required,
               skills_canonical, description_summary,
               parse_version
        FROM jd_raw
        WHERE description IS NOT NULL
    """)).mappings().all()

    total = len(rows)
    buckets = {"clean": 0, "ok": 0, "dirty": 0, "very_dirty": 0}
    llm_parsed = sum(1 for r in rows if (r.get("parse_version") or "") == "llm-v1")
    rule_parsed = sum(1 for r in rows if (r.get("parse_version") or "") == "rule-v1")
    not_parsed  = sum(1 for r in rows if not r.get("parse_version"))

    scores = []
    for r in rows:
        s = quality_score(dict(r))
        scores.append(s)
        if s >= 80:
            buckets["clean"] += 1
        elif s >= CLEAN_THRESHOLD:
            buckets["ok"] += 1
        elif s >= 40:
            buckets["dirty"] += 1
        else:
            buckets["very_dirty"] += 1

    avg_score = round(sum(scores) / total, 1) if total else 0
    need_clean = buckets["dirty"] + buckets["very_dirty"]

    return {
        "total": total,
        "avg_quality_score": avg_score,
        "clean_80plus": buckets["clean"],
        "ok_70_79": buckets["ok"],
        "dirty_40_69": buckets["dirty"],
        "very_dirty_under40": buckets["very_dirty"],
        "need_llm_clean": need_clean,
        "already_llm_parsed": llm_parsed,
        "rule_parsed": rule_parsed,
        "not_parsed": not_parsed,
    }
