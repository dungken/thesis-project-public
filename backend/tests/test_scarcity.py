"""Phase 0 tests — scarcity scoring. Thuần, không cần DB (test `score_market`)."""
import pytest

from services.ontology import SkillOntology
from services.scarcity import (
    MarketSignal,
    requires_depth,
    score_market,
    scarcity_for,
)


@pytest.fixture(scope="module")
def ontology():
    return SkillOntology()


# ─── difficulty proxy (REQUIRES depth) ──────────────────────────────────────

def test_requires_depth_leaf_is_zero(ontology):
    # HTML không có tiền đề REQUIRES → depth 0
    assert requires_depth(ontology, "HTML") == 0
    assert requires_depth(ontology, "Docker") == 0  # Docker là leaf prereq


def test_requires_depth_deeper_for_chained_skill(ontology):
    # Kubernetes REQUIRES Docker → depth >= 1
    assert requires_depth(ontology, "Kubernetes") >= 1
    # Helm REQUIRES Kubernetes REQUIRES Docker → sâu hơn Kubernetes
    assert requires_depth(ontology, "Helm") > requires_depth(ontology, "Kubernetes")


def test_requires_depth_unknown_skill(ontology):
    assert requires_depth(ontology, "TotallyMadeUpSkill") == 0


# ─── ranking: skill khan hiếm > skill bão hòa ───────────────────────────────

def test_scarce_skill_ranks_above_saturated(ontology):
    signals = {
        # git: bão hòa — demand cao, không tăng, junior, depth 0
        "Git": MarketSignal("Git", demand_now=100, demand_prev=100.0, seniority_mean=1.0),
        # kubernetes: khan hiếm — demand thấp, đang tăng mạnh, senior, depth sâu
        "Kubernetes": MarketSignal("Kubernetes", demand_now=20, demand_prev=8.0, seniority_mean=4.5),
    }
    scores = score_market(signals, ontology)
    assert scores["Kubernetes"].scarcity > scores["Git"].scarcity
    # Git bão hòa ở cả ba mặt → điểm thấp
    assert scores["Git"].scarcity < 0.5
    # mọi thành phần có mặt (không cold_start)
    assert scores["Kubernetes"].time_score is not None
    assert scores["Kubernetes"].seniority_score is not None


def test_difficulty_breaks_tie_when_market_equal(ontology):
    # cùng demand/velocity/seniority → chỉ khác độ khó học
    common = dict(demand_now=50, demand_prev=40.0, seniority_mean=3.0)
    signals = {
        "HTML": MarketSignal("HTML", **common),          # depth 0
        "Kubernetes": MarketSignal("Kubernetes", **common),  # depth >=1
    }
    scores = score_market(signals, ontology)
    assert scores["Kubernetes"].scarcity > scores["HTML"].scarcity


# ─── cold_start: thiếu lịch sử → tắt proxy time, vẫn có điểm ─────────────────

def test_cold_start_disables_time_but_still_scores(ontology):
    signals = {
        "Kubernetes": MarketSignal("Kubernetes", demand_now=20, demand_prev=None, seniority_mean=4.5),
        "Git": MarketSignal("Git", demand_now=100, demand_prev=None, seniority_mean=1.0),
    }
    scores = score_market(signals, ontology, cold_start=True)
    assert scores["Kubernetes"].time_score is None
    assert scores["Kubernetes"].cold_start is True
    # vẫn xếp hạng được nhờ seniority + difficulty
    assert scores["Kubernetes"].scarcity > scores["Git"].scarcity


def test_empty_signals_returns_empty(ontology):
    assert score_market({}, ontology) == {}


def test_scarcity_for_case_insensitive(ontology):
    signals = {"Kubernetes": MarketSignal("Kubernetes", demand_now=20, demand_prev=8.0, seniority_mean=4.5)}
    scores = score_market(signals, ontology)
    assert scarcity_for("kubernetes", scores) is not None
    assert scarcity_for("KUBERNETES", scores).skill == "Kubernetes"
    assert scarcity_for("nope", scores) is None
