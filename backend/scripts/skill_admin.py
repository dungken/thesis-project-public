"""Thin CLI to drive the skill-learning loop without HTTP (same service funcs
as the /api/admin router).

    set -a; . ./.env; set +a
    PYTHONPATH=. python scripts/skill_admin.py extract --n 8 --lang vi
    PYTHONPATH=. python scripts/skill_admin.py gate --auto-freq 2
    PYTHONPATH=. python scripts/skill_admin.py candidates
    PYTHONPATH=. python scripts/skill_admin.py stats
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from shared.db_session import SessionLocal
from models.database import SkillCandidateDB, SkillOntologyDB, SkillAliasDB
from services.skill_pipeline import run_extract_batch
from services.skill_gate import auto_gate, promote, reject


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--n", type=int, default=10); e.add_argument("--lang", default="any")
    bf = sub.add_parser("backfill")
    bf.add_argument("--chunk", type=int, default=20); bf.add_argument("--max", type=int, default=3000)
    bf.add_argument("--lang", default="any"); bf.add_argument("--sleep", type=float, default=2.0)
    g = sub.add_parser("gate"); g.add_argument("--auto-freq", type=int, default=3)
    g.add_argument("--auto-consistency", type=float, default=0.8); g.add_argument("--gray-freq", type=int, default=2)
    c = sub.add_parser("candidates"); c.add_argument("--decision", default=None)
    ap_ = sub.add_parser("approve"); ap_.add_argument("--id", type=int, required=True)
    rj = sub.add_parser("reject"); rj.add_argument("--id", type=int, required=True)
    sub.add_parser("ontology"); sub.add_parser("stats")
    args = ap.parse_args()

    db = SessionLocal()
    try:
        if args.cmd == "extract":
            print(json.dumps(run_extract_batch(db, n=args.n, lang=args.lang), indent=2))
        elif args.cmd == "backfill":
            total = 0
            while total < args.max:
                res = run_extract_batch(db, n=args.chunk, lang=args.lang, only_new=True)
                got, fails = res["jds_processed"], res["fails"]
                total += got
                print(f"[backfill] +{got} JD (total {total}) | fails={fails} | "
                      f"resolved={res['resolved_in_ontology']} staged={res['staged_new']}", flush=True)
                if got == 0 and fails == 0:
                    print("[backfill] hết JD mới — XONG."); break
                if got == 0 and fails > 0:
                    print("[backfill] cả mẻ đều fail (có thể hết hạn mức ngày). "
                          "Dừng — chạy lại lệnh này sau, nó tự tiếp tục."); break
                time.sleep(args.sleep)
            print(f"[backfill] tổng đã xử lý phiên này: {total} JD")
        elif args.cmd == "gate":
            print(json.dumps(auto_gate(db, args.auto_freq, args.auto_consistency, args.gray_freq), indent=2))
        elif args.cmd == "candidates":
            q = db.query(SkillCandidateDB)
            if args.decision:
                q = q.filter(SkillCandidateDB.decision == args.decision)
            rows = q.order_by(SkillCandidateDB.freq.desc(), SkillCandidateDB.consistency.desc()).limit(60).all()
            print(f"{'id':>4} {'freq':>4} {'cons':>5} {'decision':<11} {'surface':<28} → canonical [type]")
            for r in rows:
                print(f"{r.id:>4} {r.freq:>4} {(r.consistency or 0):>5.2f} {r.decision:<11} "
                      f"{r.surface[:28]:<28} → {r.proposed_canonical} [{r.proposed_type}]")
        elif args.cmd == "approve":
            print(promote(db, args.id))
        elif args.cmd == "reject":
            print(reject(db, args.id))
        elif args.cmd == "ontology":
            tot = db.query(SkillOntologyDB).count()
            learned = db.query(SkillOntologyDB).filter(SkillOntologyDB.status == "learned").count()
            al = db.query(SkillAliasDB).count()
            al_l = db.query(SkillAliasDB).filter(SkillAliasDB.status == "learned").count()
            print(f"ontology: {tot} (learned {learned}) | aliases: {al} (learned {al_l})")
            for r in db.query(SkillOntologyDB).filter(SkillOntologyDB.status == "learned").limit(40):
                print(f"  + {r.canonical} [{r.skill_type}]")
            for r in db.query(SkillAliasDB).filter(SkillAliasDB.status == "learned").limit(40):
                print(f"  alias {r.alias} ({r.lang}) → {r.canonical}")
        elif args.cmd == "stats":
            from services.skill_gate import classify  # noqa
            print("ontology:", db.query(SkillOntologyDB).count(),
                  "| aliases:", db.query(SkillAliasDB).count(),
                  "| candidates:", db.query(SkillCandidateDB).count())
    finally:
        db.close()


if __name__ == "__main__":
    main()
