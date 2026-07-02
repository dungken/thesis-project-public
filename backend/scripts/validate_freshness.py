"""Validate Multi-criteria CV Freshness Framework (§3.2.3, Chương 4.4).

Sinh bộ ≥40 CV (fresh + stale, phủ nhiều role × seniority) từ skill THẬT trong
`skill_trends`, chấm bằng `MultiCriteriaFreshnessEngine`, rồi đo:
  (1) Cohen's d phân biệt nhóm cập-nhật vs lỗi-thời (tổng thể + per-role)
  (2) Tính đơn điệu (monotonic build-up) khi bồi đắp CV
  (3) Sensitivity analysis: nhiễu loạn trọng số (Monte Carlo) → kết luận có ổn định?

Xuất các bảng Markdown sẵn để dán vào báo cáo (Bảng 4.6–4.8).

Chạy từ thư mục backend:
    DATABASE_URL=postgresql://postgres:postgres@localhost:5432/cv_assistant \
    PYTHONPATH=. .venv/bin/python scripts/validate_freshness.py
    # tùy chọn: --report ../thesis_report/assets/chuong4/bang/freshness_validate.md
"""
from __future__ import annotations

import argparse
import math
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

from services.engines import get_multi_engine
from services.freshness_engine import CVProfileInput, CVSkillInput, _role_alias_list, weights_for

CUR_YEAR = 2026
ROLES = ["backend", "frontend", "fullstack", "data_engineer",
         "data_scientist", "ai_engineer", "devops"]
SENIORITIES = ["junior", "mid", "senior"]
SENIORITY_YEARS = {"junior": 1.0, "mid": 3.0, "senior": 6.0}
STALE_SKILLS = ["jQuery", "AngularJS", "PHP", "Flash", "Backbone.js", "CoffeeScript"]


def db_session():
    url = os.environ["DATABASE_URL"]
    engine = create_engine(url, future=True)
    return sessionmaker(bind=engine, future=True)()


def top_skills(db, role: str, k: int = 8) -> list[str]:
    aliases = _role_alias_list(role)
    rows = db.execute(text(
        "SELECT skill_canonical, SUM(demand_count) d FROM skill_trends "
        "WHERE window_days=7 AND role = ANY(:roles) "
        "GROUP BY skill_canonical ORDER BY d DESC LIMIT :k"
    ), {"roles": aliases, "k": k}).fetchall()
    return [r[0] for r in rows]


def make_fresh(role: str, seniority: str, ideal: list[str], rng: random.Random) -> CVProfileInput:
    # Biến thiên có kiểm soát để tạo variance thực tế (tránh CV "quá đồng nhất")
    n_sk = rng.randint(5, min(8, len(ideal)))
    rec = lambda: rng.choice([CUR_YEAR, CUR_YEAR, CUR_YEAR - 1])  # đa số rất mới
    nproj = rng.randint(2, 4)
    degree = rng.choice(["Bachelor", "Bachelor", "Master"])
    ach = rng.choice(["Giải nhất hackathon; AWS Certified; học bổng",
                      "AWS Certified; open source contributor",
                      "Giải nhì ICPC; chứng chỉ chuyên môn"])
    lang = rng.choice(["IELTS 7.0 / TOEIC 850", "TOEIC 800", "IELTS 6.5"])
    return CVProfileInput(
        skills=[CVSkillInput(name=s, last_used_year=rec()) for s in ideal[:n_sk]],
        role=role, seniority=seniority,
        years_experience=SENIORITY_YEARS[seniority] + rng.uniform(-0.5, 1.0),
        past_job_titles=[f"{seniority} {role} developer"],
        num_projects=nproj, project_skill_counts=[rng.randint(3, 6) for _ in range(nproj)],
        degree=degree, major="Computer Science",
        achievement_text=ach, language_text=lang,
        has_contact=True, has_summary=True, has_education=True,
        has_experience=True, has_skills=True, has_projects=True,
    )


def make_stale(role: str, seniority: str, ideal: list[str], rng: random.Random) -> CVProfileInput:
    # 0-1 skill ideal nhưng cũ + vài skill lỗi thời, recency thấp, hồ sơ thiếu
    skills = []
    if ideal and rng.random() < 0.5:
        skills.append(CVSkillInput(name=ideal[0], last_used_year=rng.randint(2016, 2019)))
    skills += [CVSkillInput(name=s, last_used_year=rng.randint(2015, 2018))
               for s in rng.sample(STALE_SKILLS, rng.randint(2, 4))]
    return CVProfileInput(
        skills=skills, role=role, seniority=seniority,
        years_experience=rng.choice([None, 0.0, 1.0]),
        past_job_titles=rng.choice([["IT support"], ["fresher"], []]),
        num_projects=rng.choice([0, 0, 1]), project_skill_counts=[],
        degree=None, major=None,
        achievement_text="", language_text=rng.choice(["", "tiếng Anh cơ bản"]),
        has_contact=True, has_summary=False, has_education=rng.random() < 0.3,
        has_experience=False, has_skills=True, has_projects=False,
    )


def score(engine, db, profile, weights=None) -> float:
    return engine.compute(db=db, profile=profile, weights=weights).score


def dim_scores(engine, db, profile) -> dict[str, float]:
    """8 điểm chiều s_d (không phụ thuộc trọng số) — tính 1 lần, tái dùng cho sensitivity."""
    res = engine.compute(db=db, profile=profile)
    return {d.name: d.score for d in res.dimensions}


def wsm(dims: dict[str, float], w: dict[str, float]) -> float:
    return sum(w.get(name, 0.0) * s for name, s in dims.items())


def cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    na, nb = len(a), len(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)) or 1e-9
    return (statistics.mean(a) - statistics.mean(b)) / pooled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--n-perturb", type=int, default=300)
    ap.add_argument("--perturb", type=float, default=0.30)
    args = ap.parse_args()

    db = db_session()
    engine = get_multi_engine()
    random.seed(42)              # cho vòng sensitivity (global random)
    rng = random.Random(7)       # cho sinh CV (tách biệt, tái lập)
    VARIANTS = 2                 # số biến thể mỗi (role × seniority)

    # ── Sinh bộ CV + chấm (tính 8 chiều 1 lần/CV) ─────────────────────────
    fresh_scores, stale_scores = [], []
    per_role = {}          # role -> (fresh[], stale[])
    dims_pairs = []        # (fresh_dims, stale_dims) — tái dùng cho sensitivity
    for role in ROLES:
        ideal = top_skills(db, role)
        if not ideal:
            continue
        per_role.setdefault(role, ([], []))
        for sen in SENIORITIES:
            w = weights_for(sen)
            for _ in range(VARIANTS):
                fd = dim_scores(engine, db, make_fresh(role, sen, ideal, rng))
                sd = dim_scores(engine, db, make_stale(role, sen, ideal, rng))
                fs, ss = wsm(fd, w), wsm(sd, w)
                fresh_scores.append(fs); stale_scores.append(ss)
                per_role[role][0].append(fs); per_role[role][1].append(ss)
                dims_pairs.append((fd, sd))

    n_cv = len(fresh_scores) + len(stale_scores)
    d_overall = cohens_d(fresh_scores, stale_scores)

    # ── Monotonic build-up (8 bước trên 1 CV gốc) ─────────────────────────
    role = ROLES[0]; ideal = top_skills(db, role)
    base = CVProfileInput(skills=[], role=role, seniority="junior",
                          has_contact=True, has_skills=True)
    steps = []
    def snap(label):
        steps.append((label, engine.compute(db=db, profile=base).score))
    snap("CV rỗng (contact+skills)")
    base.skills = [CVSkillInput(ideal[0], CUR_YEAR)]; snap("+1 skill hot")
    base.skills += [CVSkillInput(s, CUR_YEAR) for s in ideal[1:4]]; snap("+3 skill hot")
    base.has_education = True; base.degree = "Bachelor"; base.major = "CNTT"; snap("+học vấn")
    base.has_experience = True; base.years_experience = 1.0; base.past_job_titles=[f"junior {role}"]; snap("+kinh nghiệm")
    base.has_projects = True; base.num_projects = 3; base.project_skill_counts=[5,5,4]; snap("+3 dự án")
    base.achievement_text = "Giải nhất hackathon; AWS Certified"; snap("+thành tích")
    base.language_text = "IELTS 7.0"; base.has_summary = True; snap("+ngoại ngữ+summary")
    mono_ok = all(steps[i][1] <= steps[i + 1][1] + 1e-6 for i in range(len(steps) - 1))

    # ── Sensitivity: nhiễu loạn trọng số (Monte Carlo) ────────────────────
    base_w = weights_for("junior")
    hold = 0
    gaps = []
    for _ in range(args.n_perturb):
        w = {d: max(0.0, v * (1 + random.uniform(-args.perturb, args.perturb)))
             for d, v in base_w.items()}
        tot = sum(w.values()) or 1.0
        w = {d: v / tot for d, v in w.items()}
        fr = statistics.mean(wsm(fd, w) for fd, _ in dims_pairs)
        st = statistics.mean(wsm(sd, w) for _, sd in dims_pairs)
        gaps.append(fr - st)
        if fr > st:
            hold += 1
    hold_pct = 100.0 * hold / args.n_perturb

    # ── Xuất Markdown ─────────────────────────────────────────────────────
    L = []
    L.append(f"## Kết quả validate Freshness (n = {n_cv} CV: "
             f"{len(fresh_scores)} fresh + {len(stale_scores)} stale)\n")
    L.append("### Bảng 4.6 — Phân biệt nhóm cập-nhật vs lỗi-thời (Cohen's d)\n")
    L.append("| Nhóm | Mean fresh | Mean stale | Δ | Cohen's d |")
    L.append("|---|---|---|---|---|")
    L.append(f"| Tổng thể | {statistics.mean(fresh_scores):.1f} | "
             f"{statistics.mean(stale_scores):.1f} | "
             f"{statistics.mean(fresh_scores)-statistics.mean(stale_scores):+.1f} | "
             f"**{d_overall:.2f}** |")
    for role, (fr, st) in per_role.items():
        if fr and st:
            L.append(f"| {role} | {statistics.mean(fr):.1f} | {statistics.mean(st):.1f} | "
                     f"{statistics.mean(fr)-statistics.mean(st):+.1f} | {cohens_d(fr,st):.2f} |")
    L.append("\n### Bảng 4.7 — Tính đơn điệu (monotonic build-up)\n")
    L.append("| Bước | Điểm |")
    L.append("|---|---|")
    for label, sc in steps:
        L.append(f"| {label} | {sc:.1f} |")
    L.append(f"\n→ Đơn điệu không vi phạm: **{'CÓ' if mono_ok else 'KHÔNG'}**\n")
    L.append("### Bảng 4.8 — Sensitivity analysis (nhiễu loạn trọng số ±%.0f%%, n=%d)\n"
             % (args.perturb * 100, args.n_perturb))
    L.append("| Chỉ số | Giá trị |")
    L.append("|---|---|")
    L.append(f"| Tỉ lệ giữ kết luận (fresh > stale) | **{hold_pct:.1f}%** |")
    L.append(f"| Δ (fresh−stale) trung bình | {statistics.mean(gaps):.1f} |")
    L.append(f"| Δ nhỏ nhất qua các perturbation | {min(gaps):.1f} |")
    out = "\n".join(L)

    print(out)
    if args.report:
        Path(args.report).write_text(out + "\n", encoding="utf-8")
        print(f"\n→ Đã ghi {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
