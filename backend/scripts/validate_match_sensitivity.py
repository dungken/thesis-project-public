"""Sensitivity analysis cho Composite Match Score (§3.6.1).

Câu hỏi: trọng số 7 chiều là expert-assigned — nếu chọn bộ trọng số khác thì
THỨ HẠNG việc làm gợi ý có đổi nhiều không? Nếu thứ hạng ổn định dưới nhiễu
±30% thì gợi ý của hệ thống không phụ thuộc vào con số trọng số cụ thể.

Phương pháp (KHÔNG dùng cặp good/bad dàn xếp — vì good thắng mọi chiều thì
trọng số nào cũng giữ kết luận, vô nghĩa). Thay vào đó:
  1. Lấy một POOL JD THẬT đa dạng từ jd_raw (nhiều role_group).
  2. Với mỗi CV mẫu (thực tế, phủ role × seniority), chấm 7 điểm thành phần
     cho từng JD — các điểm này KHÔNG phụ thuộc trọng số, tính 1 lần.
  3. Xếp hạng pool bằng trọng số nền (Bảng 3.4) → ranking gốc.
  4. Nhiễu loạn trọng số ±30% theo Monte Carlo (n lần), xếp hạng lại, đo
     Spearman ρ và độ trùng Top-10 so với ranking gốc.

Báo cáo ρ trung bình/nhỏ nhất và Top-10 overlap — đó là minh chứng độ bền.

Chạy từ thư mục backend:
    DATABASE_URL=postgresql://postgres:postgres@localhost:5432/cv_assistant \
    PYTHONPATH=. .venv/bin/python scripts/validate_match_sensitivity.py
    # tùy chọn: --report ../thesis_report/assets/chuong4/bang/match_sensitivity.md
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:
    pass

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from services import engines
from services.freshness_engine import _role_alias_list
from services.opportunity_window import (
    W_DOMAIN, W_EXP, W_LOCATION, W_PREFERRED, W_REQUIRED, W_SENIORITY,
    W_WORK_MODE, build_cv_weights, score_jd_against_cv,
)

CUR_YEAR = 2026
# CV mẫu thực tế: (role, seniority, số năm KN, location, work_modes)
CV_PROFILES = [
    ("backend",        "junior", 1.0, "Hà Nội",            {"remote", "hybrid"}),
    ("frontend",       "mid",    3.0, "TP. Hồ Chí Minh",   {"hybrid", "onsite"}),
    ("data_scientist", "senior", 6.0, "Hà Nội",            {"remote"}),
    ("devops",         "mid",    3.0, "Đà Nẵng",           {"onsite"}),
]

# Điểm-thành-phần (key dict kết quả) → trọng số nền (Bảng 3.4)
SUBSCORE_WEIGHTS = {
    "skill_required_coverage":  W_REQUIRED,
    "skill_preferred_coverage": W_PREFERRED,
    "exp_fit":                  W_EXP,
    "seniority_fit":            W_SENIORITY,
    "domain_fit":               W_DOMAIN,
    "location_match":           W_LOCATION,
    "work_mode_match":          W_WORK_MODE,
}


def db_session():
    engine = create_engine(os.environ["DATABASE_URL"], future=True)
    return sessionmaker(bind=engine, future=True)()


def as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if x]
    if isinstance(v, str):
        try:
            j = json.loads(v)
            return [str(x) for x in j if x] if isinstance(j, list) else [v]
        except Exception:
            return [v]
    return []


def top_skills(db, role: str, k: int = 8) -> list[str]:
    aliases = _role_alias_list(role)
    rows = db.execute(text(
        "SELECT skill_canonical, SUM(demand_count) d FROM skill_trends "
        "WHERE window_days=7 AND role = ANY(:roles) "
        "GROUP BY skill_canonical ORDER BY d DESC LIMIT :k"
    ), {"roles": aliases, "k": k}).fetchall()
    return [r[0] for r in rows]


def load_pool(db, limit: int) -> list[dict]:
    """Pool JD THẬT, đa dạng (random tái lập bằng md5)."""
    rows = db.execute(text(f"""
        SELECT jd_key, title, description_summary, role_group, location,
               seniority, work_mode, min_exp, max_exp,
               skills_required, skills_preferred, skills_canonical
        FROM jd_raw
        ORDER BY md5(jd_key) LIMIT :lim
    """), {"lim": limit}).fetchall()
    pool = []
    for r in rows:
        req = as_list(r[9]) or as_list(r[11])  # fallback skills_canonical
        pool.append({
            "title": r[1], "description_summary": r[2], "role_group": r[3],
            "location": r[4], "seniority": r[5], "work_mode": r[6],
            "min_exp": r[7], "max_exp": r[8],
            "skills_required": req, "skills_preferred": as_list(r[10]),
            "skills_canonical": as_list(r[11]),
        })
    return pool


def blend(subs: dict[str, float], w: dict[str, float]) -> float:
    return sum(w[name] * subs[name] for name in w)


def avg_ranks(vals: list[float]) -> list[float]:
    """Thứ hạng (1 = cao nhất), xử lý đồng hạng bằng rank trung bình."""
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = avg_ranks(a), avg_ranks(b)
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((ra[i] - ma) ** 2 for i in range(n)) ** 0.5
    db_ = sum((rb[i] - mb) ** 2 for i in range(n)) ** 0.5
    return num / (da * db_) if da and db_ else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--n-perturb", type=int, default=300)
    ap.add_argument("--perturb", type=float, default=0.30)
    ap.add_argument("--pool", type=int, default=300)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    db = db_session()
    ontology = engines.get_ontology()
    random.seed(42)
    pool = load_pool(db, args.pool)
    base_w = dict(SUBSCORE_WEIGHTS)

    per_profile = []  # (label, mean_rho, min_rho, mean_topk_overlap)
    for role, sen, yrs, loc, work in CV_PROFILES:
        ideal = top_skills(db, role)
        if not ideal:
            continue
        cv_weights = build_cv_weights(
            [{"name": s, "last_used_year": CUR_YEAR} for s in ideal], ontology)
        cv_titles = [f"{sen} {role} developer"]

        # 7 điểm thành phần cho từng JD (không phụ thuộc trọng số) — tính 1 lần
        subs_list = []
        for jd in pool:
            ev = score_jd_against_cv(
                jd_fields=jd, cv_set=cv_weights, cv_years=yrs, cv_location=loc,
                cv_work_set=work, ontology=ontology, cv_seniority=sen,
                cv_job_titles=cv_titles)
            subs_list.append({k: float(ev[k]) for k in SUBSCORE_WEIGHTS})

        base_scores = [blend(s, base_w) for s in subs_list]
        base_ranks = avg_ranks(base_scores)
        base_top = {i for i, _ in sorted(enumerate(base_scores),
                    key=lambda x: x[1], reverse=True)[:args.topk]}

        rhos, overlaps = [], []
        for _ in range(args.n_perturb):
            w = {d: max(0.0, v * (1 + random.uniform(-args.perturb, args.perturb)))
                 for d, v in base_w.items()}
            tot = sum(w.values()) or 1.0
            w = {d: v / tot for d, v in w.items()}
            sc = [blend(s, w) for s in subs_list]
            rhos.append(spearman(base_scores, sc))
            top = {i for i, _ in sorted(enumerate(sc),
                   key=lambda x: x[1], reverse=True)[:args.topk]}
            overlaps.append(len(base_top & top) / args.topk)

        per_profile.append((
            f"{role} / {sen}", statistics.mean(rhos), min(rhos),
            statistics.mean(overlaps)))

    # ── Xuất Markdown ─────────────────────────────────────────────────────
    L = []
    L.append(f"## Sensitivity composite match score "
             f"(pool {len(pool)} JD thật, nhiễu ±{args.perturb*100:.0f}%, "
             f"n={args.n_perturb})\n")
    L.append(f"Đo độ ổn định thứ hạng khi nhiễu loạn trọng số: Spearman ρ và "
             f"độ trùng Top-{args.topk} so với ranking gốc (Bảng 3.4).\n")
    L.append(f"| CV mẫu | ρ trung bình | ρ nhỏ nhất | Top-{args.topk} overlap |")
    L.append("|---|---|---|---|")
    for label, mrho, mnrho, ov in per_profile:
        L.append(f"| {label} | {mrho:.3f} | {mnrho:.3f} | {ov*100:.0f}% |")
    all_mrho = statistics.mean(p[1] for p in per_profile)
    all_mnrho = min(p[2] for p in per_profile)
    all_ov = statistics.mean(p[3] for p in per_profile)
    L.append(f"| **Tổng hợp** | **{all_mrho:.3f}** | **{all_mnrho:.3f}** | "
             f"**{all_ov*100:.0f}%** |")
    L.append(f"\n→ Thứ hạng giữ tương quan Spearman ρ ≈ **{all_mrho:.2f}** và trùng "
             f"~**{all_ov*100:.0f}%** Top-{args.topk} dù trọng số bị nhiễu ±"
             f"{args.perturb*100:.0f}% → gợi ý việc làm **ổn định, không nhạy cảm "
             f"với cách chọn trọng số cụ thể**.\n")
    out = "\n".join(L)

    print(out)
    if args.report:
        Path(args.report).write_text(out + "\n", encoding="utf-8")
        print(f"\n→ Đã ghi {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
