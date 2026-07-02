"""Reset the JD-evaluation / skill-learning state to re-run from scratch (0%).

Clears: skill_jd_extraction (progress), skill_candidate (staging), the LEARNED
rows of skill_ontology/skill_alias (keeps the 447 seed), and un-stamps
jd_raw.parse_version='llm-v1' so every JD can be re-evaluated.

Does NOT restore original crawler field values that earlier LLM runs overwrote
(no backup) — re-running re-derives them with the current (fixed) logic.

    DATABASE_URL=postgresql://postgres:postgres@localhost:5432/cv_assistant \
    PYTHONPATH=. python scripts/reset_eval.py            # dry-run (shows counts)
    ... python scripts/reset_eval.py --yes               # actually reset
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import text
from shared.db_session import engine


def counts(c):
    q = lambda s: c.execute(text(s)).scalar()
    return {
        "jds_done (skill_jd_extraction distinct)": q("SELECT count(DISTINCT jd_key) FROM skill_jd_extraction"),
        "skill_jd_extraction rows": q("SELECT count(*) FROM skill_jd_extraction"),
        "skill_candidate rows": q("SELECT count(*) FROM skill_candidate"),
        "ontology learned": q("SELECT count(*) FROM skill_ontology WHERE status='learned'"),
        "alias learned": q("SELECT count(*) FROM skill_alias WHERE status='learned'"),
        "jd_raw llm-v1": q("SELECT count(*) FROM jd_raw WHERE parse_version='llm-v1'"),
    }


def main():
    apply = "--yes" in sys.argv
    with engine.begin() as c:
        before = counts(c)
        print("TRƯỚC:", before)
        if not apply:
            print("\n(dry-run) Thêm --yes để thực sự reset.")
            return
        c.execute(text("DELETE FROM skill_jd_extraction"))
        c.execute(text("DELETE FROM skill_candidate"))
        c.execute(text("DELETE FROM skill_alias WHERE status='learned'"))
        c.execute(text("DELETE FROM skill_ontology WHERE status='learned'"))
        c.execute(text("UPDATE jd_raw SET parse_version = NULL WHERE parse_version = 'llm-v1'"))
        after = counts(c)
        print("SAU :", after)
        print("\n✅ Reset xong — progress về 0%. Chạy lại 'Đánh giá JD' (để 'chỉ JD score <' = 100 để quét tất cả).")


if __name__ == "__main__":
    main()
