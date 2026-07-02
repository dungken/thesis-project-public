"""Next Best Move — Actionable Recourse engine (Phase 1: bottleneck ranking).

Biến output 8-chiều của `MultiCriteriaFreshnessEngine` thành CHẨN ĐOÁN ĐIỂM NGHẼN:
chiều nào, nếu cải thiện, mang lại đòn bẩy cao nhất với công sức ít nhất.

Theo Theory of Constraints + Actionable Recourse: nghẽn KHÔNG phải chiều điểm
thấp nhất, mà là chiều tối đa hóa:

    bottleneck = (gap × weight × mutability) / cost

  - gap         = (100 - score)/100        — còn cách hoàn hảo bao xa
  - weight      = ω_d của (role, seniority) — vai trò coi trọng chiều này tới đâu (đòn bẩy)
  - mutability  ∈ [0,1]                     — có khả thi đổi trong tầm vài tháng không
  - cost        > 0 (≈ tuần công)           — nếu khả thi, tốn bao công

mutability vs cost là HAI khái niệm phân biệt: mutability = khả thi trong horizon
(năm KN/bằng cấp ≈ không đổi được ngắn hạn); cost = nếu khả thi thì tốn bao nhiêu
(sửa completeness rẻ, học ngoại ngữ đắt). Vì cả hai là heuristic → `sensitivity_check`
chứng minh top-1 ỔN ĐỊNH khi perturb mutability ±30% (kết quả không phụ thuộc cách
chọn hằng số).
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from services.freshness_engine import DimensionScore


# ─── Mutability & Cost per dimension (có biện luận) ────────────────────────────
# mutability: khả thi đổi trong ~vài tháng (1.0 = sửa ngay; 0.1 = gần như bất biến)
MUTABILITY: dict[str, float] = {
    "completeness": 1.0,       # thêm section/sửa format — làm ngay hôm nay
    "project": 0.8,            # build dự án trong vài tuần
    "skill": 0.7,              # học skill trong tuần–tháng
    "achievement": 0.6,        # thi cert đạt được trong tháng
    "market_alignment": 0.6,   # cải thiện theo skill
    "language": 0.4,           # nâng ngoại ngữ — chậm
    "experience": 0.1,         # không tua nhanh được số năm KN
    "education": 0.1,          # không đổi bằng cấp nhanh
}

# cost: công sức tương đối nếu khả thi (≈ tuần)
COST: dict[str, float] = {
    "completeness": 0.5,
    "skill": 4.0,
    "market_alignment": 4.0,
    "project": 6.0,
    "achievement": 8.0,
    "language": 12.0,
    "experience": 52.0,        # cả năm+ → gần như không phải nước đi khả thi
    "education": 104.0,
}

_DEFAULT_MUTABILITY = 0.5
_DEFAULT_COST = 4.0


@dataclass
class Bottleneck:
    dim: str
    score: float          # s_d ∈ [0,100]
    weight: float         # ω_d
    gap: float            # (100 - score)/100
    mutability: float
    cost: float
    leverage: float       # raw (gap × weight × mutability)/cost
    rank_score: float     # leverage chuẩn hóa về [0,1] (top = 1.0)


def _leverage(dim: DimensionScore, mutability: float, cost: float) -> float:
    gap = max(0.0, (100.0 - dim.score) / 100.0)
    return gap * dim.weight * mutability / max(cost, 1e-6)


def rank_bottlenecks(
    dimensions: list[DimensionScore],
    mutability_override: Optional[dict[str, float]] = None,
) -> list[Bottleneck]:
    """Xếp các chiều theo đòn bẩy giảm dần. `mutability_override` để chạy
    sensitivity (perturb mutability)."""
    mut = dict(MUTABILITY)
    if mutability_override:
        mut.update(mutability_override)

    raw: list[Bottleneck] = []
    for d in dimensions:
        m = mut.get(d.name, _DEFAULT_MUTABILITY)
        c = COST.get(d.name, _DEFAULT_COST)
        lev = _leverage(d, m, c)
        raw.append(Bottleneck(
            dim=d.name, score=d.score, weight=d.weight,
            gap=round(max(0.0, (100.0 - d.score) / 100.0), 4),
            mutability=m, cost=c, leverage=lev, rank_score=0.0,
        ))

    max_lev = max((b.leverage for b in raw), default=0.0) or 1.0
    for b in raw:
        b.rank_score = round(b.leverage / max_lev, 4)
        b.leverage = round(b.leverage, 6)
    raw.sort(key=lambda b: b.leverage, reverse=True)
    return raw


def sensitivity_check(
    dimensions: list[DimensionScore],
    perturb: float = 0.30,
    n: int = 300,
    seed: int = 42,
    threshold: float = 0.8,
) -> dict:
    """Perturb mutability mỗi chiều ±`perturb` ngẫu nhiên `n` lần → đo tần suất
    top-1 nghẽn giữ nguyên. Nếu agreement ≥ threshold → kết luận robust, không
    phụ thuộc cách chọn hằng số mutability.
    """
    baseline = rank_bottlenecks(dimensions)
    if not baseline:
        return {"top1": None, "agreement": 0.0, "stable": False, "alternatives": {}}
    base_top = baseline[0].dim
    rng = random.Random(seed)
    matches = 0
    alts: Counter[str] = Counter()
    for _ in range(n):
        override = {
            dim: MUTABILITY[dim] * rng.uniform(1 - perturb, 1 + perturb)
            for dim in MUTABILITY
        }
        top = rank_bottlenecks(dimensions, mutability_override=override)[0].dim
        if top == base_top:
            matches += 1
        else:
            alts[top] += 1
    agreement = matches / n
    return {
        "top1": base_top,
        "agreement": round(agreement, 3),
        "stable": agreement >= threshold,
        "alternatives": dict(alts),
    }
