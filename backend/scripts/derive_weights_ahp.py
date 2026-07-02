"""Suy trọng số bằng AHP (Saaty) cho hai bộ trọng số WSM của hệ thống:
  (1) 8 chiều Freshness — một bộ cho mỗi nhóm seniority (§3.2.2);
  (2) 7 chiều Composite Match Score của Opportunity Window (§3.5.1).

Đầu vào: ma trận so sánh cặp theo thang Saaty 1–9 (so sánh 2 chiều một lần, dễ
lập luận hơn gõ thẳng trọng số). Đầu ra: trọng số = principal eigenvector
(chuẩn hoá Σ=1) + Consistency Ratio (CR). Hợp lệ khi CR < 0.10 (Saaty).
Tái lập: `python scripts/derive_weights_ahp.py`.

Tham chiếu phương pháp: Taherdoost 2017 (AHP step-by-step) — [9].
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Random Index của Saaty cho ma trận ngẫu nhiên (dùng tính CR).
SATTY_RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
            6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

# Thang Saaty hợp lệ cho việc làm tròn tỉ số cường độ ưu tiên.
SATTY_SCALE = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)


def to_satty(ratio: float) -> float:
    """Làm tròn tỉ số cường độ về thang Saaty (1..9 hoặc nghịch đảo)."""
    if ratio >= 1.0:
        return float(SATTY_SCALE[np.argmin(np.abs(SATTY_SCALE - ratio))])
    return 1.0 / float(SATTY_SCALE[np.argmin(np.abs(SATTY_SCALE - 1.0 / ratio))])


def build_pairwise(intensity: np.ndarray) -> np.ndarray:
    """Ma trận so sánh cặp nghịch đảo từ vector cường độ ưu tiên (làm tròn Saaty)."""
    n = len(intensity)
    A = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a = to_satty(intensity[i] / intensity[j])
            A[i, j] = a
            A[j, i] = 1.0 / a
    return A


def round_to_sum1(w: np.ndarray, ndigits: int = 3) -> np.ndarray:
    """Làm tròn về ndigits chữ số nhưng giữ Σ = 1.000 (bù dư vào phần tử lớn nhất)."""
    r = np.round(w, ndigits)
    r[int(np.argmax(w))] += round(1.0 - r.sum(), ndigits)
    return r


def ahp_weights(A: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Eigenvector ưu tiên (chuẩn hoá Σ=1, làm tròn 3 chữ số) + λmax + CR."""
    n = A.shape[0]
    eigvals, eigvecs = np.linalg.eig(A)
    k = int(np.argmax(eigvals.real))
    w = np.abs(eigvecs[:, k].real)
    w = round_to_sum1(w / w.sum())
    lam_max = eigvals[k].real
    ci = (lam_max - n) / (n - 1)
    cr = ci / SATTY_RI[n]
    return w, lam_max, cr


def fmt_matrix(A: np.ndarray, dims: list[str]) -> str:
    def cell(x: float) -> str:
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"1/{int(round(1 / x))}"
    n = len(dims)
    head = "| | " + " | ".join(d[:4] for d in dims) + " |\n"
    head += "|---|" + "---|" * n + "\n"
    rows = ""
    for i in range(n):
        rows += f"| **{dims[i][:4]}** | " + " | ".join(cell(A[i, j]) for j in range(n)) + " |\n"
    return head + rows


# ── (1) Freshness 8 chiều — cường độ ưu tiên theo seniority (§3.2.2) ──────────
#   Lý lẽ: fresher/junior dựa Project+Skill bù kinh nghiệm; senior dồn về
#   Experience; Skill và Market Alignment giữ tầm quan trọng xuyên seniority.
DIMS_FRESHNESS = ["Skill", "Experience", "Project", "Education",
                  "Achievement", "Language", "Completeness", "Market Alignment"]
INTENSITY_FRESHNESS = {
    "junior": np.array([0.25, 0.10, 0.20, 0.10, 0.05, 0.05, 0.10, 0.15]),
    "mid":    np.array([0.25, 0.15, 0.20, 0.05, 0.05, 0.05, 0.10, 0.15]),
    "senior": np.array([0.25, 0.25, 0.10, 0.10, 0.05, 0.05, 0.05, 0.15]),
}

# ── (2) Composite Match Score 7 chiều — Opportunity Window (§3.5.1) ───────────
#   Lý lẽ: nhấn các blocker cứng (required skill, seniority, experience), rồi
#   tới domain/preferred, cuối cùng location & work_mode (mềm, dễ thoả hiệp).
DIMS_MATCH = ["Required skill", "Preferred skill", "Experience fit",
              "Seniority", "Domain", "Location", "Work mode"]
INTENSITY_MATCH = np.array([0.40, 0.08, 0.14, 0.18, 0.12, 0.04, 0.04])


def derive(label: str, dims: list[str], intensity: np.ndarray, out: list[str]) -> np.ndarray:
    A = build_pairwise(intensity)
    w, lam, cr = ahp_weights(A)
    n = len(dims)
    ok = "✓" if cr < 0.10 else "✗ KHÔNG ĐẠT"
    out.append(f"\n## {label}  (λmax = {lam:.3f}, CI = {(lam-n)/(n-1):.4f}, **CR = {cr:.4f}** {ok})\n")
    out.append("\n**Ma trận so sánh cặp:**\n")
    out.append(fmt_matrix(A, dims))
    out.append("\n**Trọng số suy ra (eigenvector):** "
               + ", ".join(f"{d}={wi:.3f}" for d, wi in zip(dims, w)) + f"  (Σ={w.sum():.3f})\n")
    print(f"{label:28s} CR={cr:.4f} {ok}  weights=" + " ".join(f"{x:.3f}" for x in w))
    return w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    out = ["# AHP — suy trọng số WSM của hệ thống\n"]
    out.append("Thang Saaty 1–9, ngưỡng chấp nhận **CR < 0.10** (Saaty).\n")

    # (1) Freshness 8 chiều theo seniority
    out.append("\n# Phần 1 — Freshness 8 chiều (§3.2.2)\n")
    fresh = {}
    for sen, inten in INTENSITY_FRESHNESS.items():
        fresh[sen] = derive(f"Freshness · {sen}", DIMS_FRESHNESS, inten, out)
    out.append("\n## Bảng trọng số AHP Freshness (Σ mỗi cột = 1.000)\n")
    out.append("| Chiều | junior/fresher | mid | senior/lead |\n|---|---|---|---|\n")
    for i, d in enumerate(DIMS_FRESHNESS):
        out.append(f"| {d} | {fresh['junior'][i]:.3f} | {fresh['mid'][i]:.3f} | {fresh['senior'][i]:.3f} |\n")

    # (2) Composite Match Score 7 chiều
    out.append("\n# Phần 2 — Composite Match Score 7 chiều (§3.5.1)\n")
    match = derive("Match score", DIMS_MATCH, INTENSITY_MATCH, out)
    out.append("\n## Bảng trọng số AHP Match (Σ = 1.000)\n")
    out.append("| Chiều | Trọng số |\n|---|---|\n")
    for d, wi in zip(DIMS_MATCH, match):
        out.append(f"| {d} | {wi:.3f} |\n")

    if args.report:
        Path(args.report).write_text("".join(out), encoding="utf-8")
        print(f"\n→ báo cáo: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
