"""Skill scarcity scoring — nền cho "Next Best Move" recourse engine + Market Intel.

Vì không có dữ liệu supply (pool CV) đủ lớn để đo "bao nhiêu ứng viên có skill X",
ta ước lượng độ khan hiếm bằng BA proxy độc lập rồi tam giác đạc (geometric mean).
Một skill chỉ đạt scarcity cao khi khan hiếm trên cả ba mặt:

  1. time       — đang lên (velocity) + base tuyệt đối còn thấp = mới nổi, chưa bão hòa.
                  Nguồn: `skill_trends` (chuỗi tuần do crawler ghi).
  2. seniority  — JD đòi skill này chủ yếu ở level cao = ít người trong pool junior có.
                  Nguồn: `jd_raw.seniority`.
  3. difficulty — chuỗi tiền đề (REQUIRES) sâu = khó học = ít người leo tới.
                  Nguồn: ontology graph (không cần DB).

Thiết kế tách đôi để test được không cần DB:
  - `_load_market()`  : đọc DB → dict[skill] = MarketSignal (phần phụ thuộc DB).
  - `score_market()`  : MarketSignal + ontology → ScarcityBreakdown (PURE, test trực tiếp).

Cảnh báo trung thực: đây là PROXY, không phải khan hiếm thật. Proxy `time` cần đủ
lịch sử tuần — history mỏng (`cold_start`) thì bỏ nó, chỉ dùng seniority + difficulty.
Validate proxy bằng salary-subset ở Phase 6 (scarcity cao ↔ lương cao hơn).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.freshness_engine import (
    TREND_WINDOW_DAYS,
    _role_alias_list,
)
from services.ontology import REQUIRES, SkillOntology

logger = logging.getLogger(__name__)


# ─── Tunables ──────────────────────────────────────────────────────────────────

JD_RECENCY_DAYS = 90          # cửa sổ jd_raw dùng cho proxy seniority
DIFFICULTY_DEPTH_CAP = 4      # độ sâu REQUIRES tối đa quy về 1.0
GEOMEAN_FLOOR = 0.05          # sàn mỗi thành phần trước geomean — tránh 1 mặt = 0 triệt tiêu hết
VELOCITY_LOOKBACK_DAYS = 7    # so demand với snapshot cách ~ngần này ngày (week-over-week)

# seniority string → level (đồng bộ với opportunity_window._SENIORITY_LEVEL)
SENIORITY_LEVEL: dict[str, int] = {
    "intern": 0, "fresher": 1, "junior": 2,
    "mid": 3, "middle": 3, "senior": 4, "lead": 5, "principal": 6,
}
_MAX_SENIORITY_LEVEL = 6


# ─── Data structures ─────────────────────────────────────────────────────────

@dataclass
class MarketSignal:
    """Tín hiệu thị trường thô cho một skill (trước khi chuẩn hóa)."""
    skill: str                              # skill_canonical như lưu trong DB
    demand_now: int = 0                     # cầu ở snapshot mới nhất (skill_trends)
    demand_prev: Optional[float] = None     # cầu tại snapshot ~1 tuần trước (None nếu cold_start)
    seniority_mean: Optional[float] = None  # seniority TB của JD đòi skill, 0..6 (None nếu thiếu)


@dataclass
class ScarcityBreakdown:
    """Điểm khan hiếm + các thành phần (minh bạch cho thesis + debug)."""
    skill: str
    scarcity: float                         # cuối cùng ∈ [0, 1]
    time_score: Optional[float] = None      # ∈ [0,1] — rising + low base; None nếu cold_start
    seniority_score: Optional[float] = None # ∈ [0,1] — lệch senior; None nếu thiếu JD
    difficulty_score: float = 0.0           # ∈ [0,1] — chuỗi tiền đề sâu
    demand_now: int = 0
    velocity: Optional[float] = None        # (now - prev)/prev — để hiển thị bằng chứng
    cold_start: bool = False


# ─── Difficulty proxy (pure ontology, no DB) ───────────────────────────────────

def requires_depth(ontology: SkillOntology, skill: str, _seen: Optional[set] = None) -> int:
    """Độ sâu chuỗi tiền đề REQUIRES của `skill` (0 nếu không có tiền đề).

    vd Helm REQUIRES Kubernetes REQUIRES Docker → depth(Helm)=2, depth(Docker)=0.
    Có cycle-guard. Dùng `.get` để không kích hoạt defaultdict tạo entry rỗng.
    """
    key = skill.lower()
    seen = _seen or set()
    if key in seen:
        return 0
    seen = seen | {key}
    prereqs = ontology.graph_out.get(key, {}).get(REQUIRES, [])
    if not prereqs:
        return 0
    return 1 + max(requires_depth(ontology, p, seen) for p in prereqs)


# ─── Normalization helpers ─────────────────────────────────────────────────────

def _minmax(values: dict[str, Optional[float]]) -> dict[str, Optional[float]]:
    """Min-max về [0,1] trên các giá trị không-None. Hằng số → 0.5. None giữ None."""
    present = [v for v in values.values() if v is not None]
    if not present:
        return {k: None for k in values}
    lo, hi = min(present), max(present)
    if hi - lo < 1e-9:
        return {k: (None if v is None else 0.5) for k, v in values.items()}
    return {k: (None if v is None else (v - lo) / (hi - lo)) for k, v in values.items()}


def _geomean_floored(components: list[float]) -> float:
    """Trung bình nhân các thành phần (đã sàn GEOMEAN_FLOOR). Rỗng → 0.5 trung tính.

    Dùng geomean (không phải mean) có chủ đích: phạt skill chỉ khan hiếm ở MỘT mặt —
    phải khan hiếm trên cả ba mới được điểm cao.
    """
    if not components:
        return 0.5
    floored = [max(c, GEOMEAN_FLOOR) for c in components]
    return math.exp(sum(math.log(c) for c in floored) / len(floored))


# ─── Pure scoring (testable without DB) ─────────────────────────────────────────

def score_market(
    signals: dict[str, MarketSignal],
    ontology: SkillOntology,
    cold_start: bool = False,
) -> dict[str, ScarcityBreakdown]:
    """MarketSignal + ontology → ScarcityBreakdown. Hàm THUẦN, không đụng DB.

    Chuẩn hóa từng proxy trên TOÀN universe (min-max) rồi gộp geomean. `cold_start`
    True → tắt proxy time (velocity không đáng tin với lịch sử mỏng).
    """
    if not signals:
        return {}

    max_now = max((s.demand_now for s in signals.values()), default=0) or 1

    # ── raw signals per skill ──
    velocity_raw: dict[str, Optional[float]] = {}
    unsaturation: dict[str, float] = {}        # 1 - base_share (càng cao càng chưa bão hòa)
    seniority_raw: dict[str, Optional[float]] = {}
    difficulty_raw: dict[str, float] = {}

    for sk, s in signals.items():
        if cold_start or s.demand_prev is None:
            velocity_raw[sk] = None
        else:
            prev = s.demand_prev if s.demand_prev > 0 else 1.0
            # chỉ tính phần TĂNG (rising) — skill đang giảm không phải "mới nổi khan hiếm"
            velocity_raw[sk] = max(0.0, (s.demand_now - prev) / prev)
        unsaturation[sk] = 1.0 - (s.demand_now / max_now)
        seniority_raw[sk] = s.seniority_mean  # 0..6 or None
        difficulty_raw[sk] = min(requires_depth(ontology, sk), DIFFICULTY_DEPTH_CAP) / DIFFICULTY_DEPTH_CAP

    velocity_norm = _minmax(velocity_raw)
    seniority_norm = _minmax(seniority_raw)

    out: dict[str, ScarcityBreakdown] = {}
    for sk, s in signals.items():
        # time = rising × chưa bão hòa (cả hai ∈ [0,1])
        vnorm = velocity_norm[sk]
        time_score = None if vnorm is None else 0.5 * vnorm + 0.5 * unsaturation[sk]
        sen_score = seniority_norm[sk]
        diff_score = difficulty_raw[sk]

        components = [c for c in (time_score, sen_score, diff_score) if c is not None]
        scarcity = _geomean_floored(components)

        # velocity hiển thị (chưa clamp về 0) để làm bằng chứng cho user
        vel_display = None
        if not (cold_start or s.demand_prev is None):
            prev = s.demand_prev if s.demand_prev > 0 else 1.0
            vel_display = (s.demand_now - prev) / prev

        out[sk] = ScarcityBreakdown(
            skill=sk,
            scarcity=round(scarcity, 4),
            time_score=None if time_score is None else round(time_score, 4),
            seniority_score=None if sen_score is None else round(sen_score, 4),
            difficulty_score=round(diff_score, 4),
            demand_now=s.demand_now,
            velocity=None if vel_display is None else round(vel_display, 4),
            cold_start=cold_start or s.demand_prev is None,
        )
    return out


# ─── DB loading ─────────────────────────────────────────────────────────────────

def _load_market(
    db: Session, role: str, snapshot_date: Optional[date] = None
) -> tuple[dict[str, MarketSignal], bool]:
    """Đọc skill_trends + jd_raw cho `role` → (signals, cold_start).

    Aggregate qua tất cả role alias (vd 'backend' → 'backend-developer').
    """
    snapshot_date = snapshot_date or date.today()
    aliases = _role_alias_list(role)
    if not aliases:
        return {}, True

    signals: dict[str, MarketSignal] = {}

    # ── Xác định 2 mốc snapshot: L (mới nhất) và P (≈1 tuần trước L) ──
    # Crawler chạy gần như hàng ngày với cửa sổ trượt 7 ngày → snapshot LIỀN KỀ
    # chồng lấp. So week-over-week (L vs snapshot cách ~7 ngày) cho velocity phản
    # ánh thay đổi tuần-qua-tuần thật, không phải nhiễu ngày-qua-ngày.
    latest = db.execute(
        text(
            "SELECT MAX(snapshot_date) FROM skill_trends "
            "WHERE window_days = :w AND role = ANY(:roles) AND snapshot_date <= :snap"
        ),
        {"w": TREND_WINDOW_DAYS, "roles": aliases, "snap": snapshot_date},
    ).scalar()
    if latest is None:
        return {}, True

    prev_date = db.execute(
        text(
            "SELECT MAX(snapshot_date) FROM skill_trends "
            "WHERE window_days = :w AND role = ANY(:roles) "
            "AND snapshot_date <= :latest - make_interval(days => :lb)"
        ),
        {"w": TREND_WINDOW_DAYS, "roles": aliases, "latest": latest, "lb": VELOCITY_LOOKBACK_DAYS},
    ).scalar()
    cold_start = prev_date is None  # chưa đủ 1 tuần lịch sử → tắt proxy time

    # demand_now tại snapshot L (aggregate qua các role alias)
    rows_now = db.execute(
        text(
            "SELECT skill_canonical, SUM(demand_count) FROM skill_trends "
            "WHERE window_days = :w AND role = ANY(:roles) AND snapshot_date = :d "
            "GROUP BY skill_canonical"
        ),
        {"w": TREND_WINDOW_DAYS, "roles": aliases, "d": latest},
    ).fetchall()
    for sk, cnt in rows_now:
        signals[sk] = MarketSignal(skill=sk, demand_now=int(cnt))

    # demand baseline tại snapshot P (~1 tuần trước) cho velocity
    if not cold_start:
        rows_prev = db.execute(
            text(
                "SELECT skill_canonical, SUM(demand_count) FROM skill_trends "
                "WHERE window_days = :w AND role = ANY(:roles) AND snapshot_date = :d "
                "GROUP BY skill_canonical"
            ),
            {"w": TREND_WINDOW_DAYS, "roles": aliases, "d": prev_date},
        ).fetchall()
        prev_map = {sk: int(cnt) for sk, cnt in rows_prev}
        # baseline = demand tại P; skill mới xuất hiện (chưa có ở P) → 0
        for sk, sig in signals.items():
            sig.demand_prev = float(prev_map.get(sk, 0))

    # ── (3) jd_raw: seniority TB của JD đòi mỗi skill ──
    start = snapshot_date - timedelta(days=JD_RECENCY_DAYS)
    jd_rows = db.execute(
        text(
            """
            SELECT skills_canonical, seniority, role
            FROM jd_raw
            WHERE source IN ('itviec', 'topcv')
              AND posted_date >= :start
            """
        ),
        {"start": start},
    ).fetchall()

    alias_low = [a.lower() for a in aliases]
    sen_sum: dict[str, float] = {}
    sen_cnt: dict[str, int] = {}
    for skills_canon, seniority, jd_role in jd_rows:
        # role filter alias substring (giống opportunity_window)
        if jd_role:
            jr = jd_role.lower()
            if not any(a in jr for a in alias_low):
                continue
        lvl = SENIORITY_LEVEL.get((seniority or "").lower())
        if lvl is None or not skills_canon:
            continue
        for sk in skills_canon:
            if not isinstance(sk, str):
                continue
            sen_sum[sk] = sen_sum.get(sk, 0.0) + lvl
            sen_cnt[sk] = sen_cnt.get(sk, 0) + 1

    for sk, total in sen_sum.items():
        # CHỈ làm giàu seniority cho skill ĐÃ có cầu trong skill_trends. Skill xuất
        # hiện lẻ tẻ trong jd_raw nhưng vắng khỏi snapshot cầu hiện tại (demand=0)
        # KHÔNG được thêm làm ứng viên — khan hiếm mà không ai tuyển thì vô nghĩa để
        # khuyến nghị học (gate-by-demand). Phần demand-weighting nằm ở smart-bet (Phase 2).
        if sk in signals:
            signals[sk].seniority_mean = total / sen_cnt[sk]

    return signals, cold_start


# ─── Public API ──────────────────────────────────────────────────────────────

def compute_scarcity(
    db: Session, role: str, ontology: SkillOntology, snapshot_date: Optional[date] = None
) -> dict[str, ScarcityBreakdown]:
    """Điểm khan hiếm cho TOÀN universe skill của `role` (key = skill_canonical)."""
    signals, cold_start = _load_market(db, role, snapshot_date)
    if not signals:
        logger.warning("scarcity: no market data for role=%s", role)
        return {}
    return score_market(signals, ontology, cold_start=cold_start)


def scarcity_for(skill: str, scores: dict[str, ScarcityBreakdown]) -> Optional[ScarcityBreakdown]:
    """Tra cứu scarcity của một skill (case-insensitive)."""
    if skill in scores:
        return scores[skill]
    low = skill.lower()
    for k, v in scores.items():
        if k.lower() == low:
            return v
    return None
