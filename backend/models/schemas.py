from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class CVDetails(BaseModel):
    skills: List[str]
    experience_years: float = 0.0
    education_level: Optional[str] = None  # Ph.D, Master, Bachelor, None

class SkillMatchRequest(BaseModel):
    cv_skills: List[str] = [] # Legacy support
    cv_details: Optional[CVDetails] = None
    jd_text: str
    jd_id: Optional[str] = None

class MultiSkillMatchRequest(BaseModel):
    cv_details: CVDetails
    jd_texts: List[str]


# ─── Knowledge Graph / Ontology Schemas ──────────────────────────────────────

class SkillNodeResponse(BaseModel):
    """Full skill node with relationships and metadata."""
    skill_id: str
    name: str
    category: Optional[str] = None
    subcategory: Optional[str] = None
    level_range: List[str] = ["intermediate", "advanced"]
    description: str = ""
    demand_score: float = 0.5
    trending: bool = False
    cost_weeks: int = 3
    relationships: Dict[str, List[str]] = {}
    required_by: List[str] = []
    leads_from: List[str] = []


class GraphNode(BaseModel):
    id: str
    label: str
    category: str = "Other"
    demand: float = 0.5
    trending: bool = False
    distance: int = 0


class GraphEdge(BaseModel):
    source: str
    target: str
    type: str


class GraphDataResponse(BaseModel):
    """Graph data for visualization (nodes + edges)."""
    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []


class SkillSearchResult(BaseModel):
    name: str
    category: str = ""
    subcategory: str = ""
    demand: float = 0.5
    trending: bool = False
    score: float = 0.0


class SkillSearchResponse(BaseModel):
    results: List[SkillSearchResult] = []
    total: int = 0


class OntologyStatsResponse(BaseModel):
    total_nodes: int = 0
    total_edges: int = 0
    edge_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    connectivity: float = 0.0
    categories: int = 0


class CategoriesResponse(BaseModel):
    categories: List[str] = []

class SemanticMatch(BaseModel):
    cv_skill: str
    jd_skill: str
    similarity: float

class OntologyMatch(BaseModel):
    cv_skill: str
    jd_skill: str
    distance: float
    relationship: str
    category: str

class SkillGapExplanation(BaseModel):
    summary: str = ""
    score_interpretation: str = ""
    gap_by_category: Dict = {}
    priority_skills: List[Dict] = []
    learning_plan: List[Dict] = []
    transferable_strengths: List[Dict] = []
    total_estimated_weeks: int = 0

class MatchedSkill(BaseModel):
    skill: str
    match_type: str  # exact, ontology, semantic
    cv_mention: str
    jd_requirement: str  # required, preferred

class MissingSkill(BaseModel):
    skill: str
    jd_requirement: str
    priority: str
    suggestion: str

class ExtraSkill(BaseModel):
    skill: str
    relevance: str
    suggestion: str

class ExperienceMatch(BaseModel):
    current: float
    required_min: float
    required_max: Optional[float] = None
    status: str  # match, partial, gap
    score: float

class EducationMatch(BaseModel):
    current: Optional[str]
    required: Optional[str]
    status: str
    score: float

class Course(BaseModel):
    id: str
    title: str
    platform: str
    url: str
    rating: float
    duration_hours: float
    price: float
    level: str
    skills: List[str]
    is_bookmarked: bool = False
    progress: float = 0.0

class LearningPhase(BaseModel):
    phase: str
    weeks: str
    skills: List[str]
    courses: List[Course] = []
    estimated_hours: float = 0.0

class LearningRoadmap(BaseModel):
    total_weeks: int
    phases: List[LearningPhase]
    current_progress: float = 0.0

class BookmarkRequest(BaseModel):
    course_id: str
    user_id: Optional[str] = "default_user"

class ProgressUpdateRequest(BaseModel):
    course_id: str
    progress: float  # 0.0 to 1.0
    user_id: Optional[str] = "default_user"

class SkillMatchResponse(BaseModel):
    analysis_id: str = "ana-123"
    jd_title: str = "Unknown Role"
    jd_company: str = "Unknown Company"
    overall_score: float
    breakdown: Dict[str, float] = Field(default_factory=lambda: {"skills": 0, "experience": 0, "education": 0})
    skills: Dict[str, List] = Field(default_factory=lambda: {"matched": [], "missing": [], "extra": []})
    experience: Optional[ExperienceMatch] = None
    education: Optional[EducationMatch] = None
    recommendations: List[str] = [] # Keeping for legacy
    course_recommendations: List[Course] = [] # US-12
    learning_roadmap: Optional[LearningRoadmap] = None # US-12
    skill_gap_explanation: Optional[SkillGapExplanation] = None
    # For legacy frontend support
    jd_skills_extracted: List[str] = []
    exact_matches: List[str] = []
    ontology_matches: List[OntologyMatch] = []
    semantic_matches: List[SemanticMatch] = []
    missing_skills: List[str] = []
    cv_profile: Dict[str, List[str]] = {}

class MultiSkillMatchResponse(BaseModel):
    results: List[SkillMatchResponse]

# ─── US-19: Market Dashboard Schemas ──────────────────────────────────────────

class SkillTrend(BaseModel):
    name: str
    count: int
    percentage: float
    growth: float = 0.0

class SkillCorrelation(BaseModel):
    skill_a: str
    skill_b: str
    weight: float

class SalaryStats(BaseModel):
    category: str
    min_salary: float
    max_salary: float
    median_salary: float
    currency: str = "USD"

class MarketOverviewResponse(BaseModel):
    top_skills: List[SkillTrend]
    industry_distribution: Dict[str, int]
    location_distribution: Dict[str, int]
    salary_overview: List[SalaryStats]
    correlations: List[SkillCorrelation]


# ─── Tuần 10: CV Freshness Score ──────────────────────────────────────────────

class FreshnessSkillInput(BaseModel):
    name: str
    last_used_year: Optional[int] = None  # e.g. 2025 from NER experience block

class FreshnessRequest(BaseModel):
    cv_skills: List[FreshnessSkillInput]
    role: str = "backend"  # backend|frontend|data|devops|ai_engineer|fullstack|mobile
    snapshot_date: Optional[str] = None  # ISO date; defaults to today

class SkillContributionItem(BaseModel):
    skill: str
    importance: float
    trend: float
    recency: float
    contribution: float

class FreshnessResponse(BaseModel):
    score: float
    role: str
    snapshot_date: str
    contributions: List[SkillContributionItem] = []
    ideal_skills: List[str] = []
    missing_ideal: List[str] = []
    cold_start: bool = False


# ─── Learning Path Optimizer — DEPRECATED, moved to _deprecated/learning_path/ ──


# ─── Tuần 14: user-state endpoints ────────────────────────────────────────────

class CVUpsertSkill(BaseModel):
    name: str
    last_used_year: Optional[int] = None

class CVUpsertRequest(BaseModel):
    user_id: str
    target_role: str = "backend"
    skills: List[CVUpsertSkill]
    # Tuần 16 — optional personal preferences. None = don't touch existing value.
    years_experience: Optional[float] = None
    preferred_location: Optional[str] = None
    preferred_work_modes: Optional[List[str]] = None
    # Multi-criteria Freshness 8-dim fields (chuong3/3.2). All optional —
    # backend uses sensible defaults for missing fields.
    seniority: Optional[str] = None             # junior|mid|senior|lead
    past_job_titles: Optional[List[str]] = None
    num_projects: Optional[int] = None
    project_skill_counts: Optional[List[int]] = None
    degree: Optional[str] = None                # Bachelor|Master|PhD|Diploma|...
    major: Optional[str] = None
    achievement_text: Optional[str] = None
    language_text: Optional[str] = None
    has_contact: Optional[bool] = None
    has_summary: Optional[bool] = None
    has_education: Optional[bool] = None
    has_experience: Optional[bool] = None
    has_skills: Optional[bool] = None
    has_projects: Optional[bool] = None
    # Tuần 17 — cross-device persistence. `name` is the history label; `full_cv`
    # is the complete parse result so the editable CV restores on any device.
    name: Optional[str] = None
    full_cv: Optional[Dict] = None

class CVUpsertResponse(BaseModel):
    user_id: str
    target_role: str
    skill_count: int
    updated_at: str
    recompute_scheduled: bool = True


# ─── Multi-criteria Freshness (chuong3/3.2) — 8-dim breakdown ────────────────

class DimensionDetailInput(BaseModel):
    label: str
    value: str
    hint: Optional[str] = None


class DimensionDetailItem(BaseModel):
    summary: str = ""
    formula: str = ""
    inputs: List[DimensionDetailInput] = []
    breakdown: List[str] = []
    tips: List[str] = []


class DimensionScoreItem(BaseModel):
    name: str
    score: float
    weight: float
    weighted: float
    detail: DimensionDetailItem = DimensionDetailItem()

class MultiCriteriaResponse(BaseModel):
    user_id: str
    role: str
    seniority: str
    snapshot_date: str
    score: float                                    # tổng Weighted Sum
    dimensions: List[DimensionScoreItem] = []       # 8 dimensions
    skill_contributions: List[SkillContributionItem] = []  # chi tiết chiều Skill
    ideal_skills: List[str] = []
    missing_ideal: List[str] = []
    cold_start: bool = False


class HealthScoreResponse(BaseModel):
    user_id: str
    role: str
    score: float
    snapshot_date: str
    contributions: List[SkillContributionItem] = []
    ideal_skills: List[str] = []
    missing_ideal: List[str] = []
    cold_start: bool = False
    # Multi-criteria breakdown — populated when /health-score uses 8-dim engine.
    dimensions: List[DimensionScoreItem] = []
    seniority: Optional[str] = None

class OpportunityJDItem(BaseModel):
    jd_key: str
    title: str
    company: str
    role: Optional[str] = None
    location: Optional[str] = None
    posted_date: str
    url: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    # Tuần 16 — enriched signal
    seniority: Optional[str] = None
    min_exp: Optional[int] = None
    max_exp: Optional[int] = None
    work_mode: Optional[str] = None
    description_summary: Optional[str] = None
    match_score: float
    skill_required_coverage: float = 0.0
    skill_preferred_coverage: float = 0.0
    exp_fit: float = 1.0
    location_match: bool = True
    work_mode_match: bool = True
    matched_skills: List[str] = []
    missing_required: List[str] = []
    missing_preferred: List[str] = []
    blockers: List[str] = []
    # Per-user application status (default "new" if not tracked)
    status: str = "new"


class AggregateMissingSkill(BaseModel):
    skill: str
    count: int     # số JD trong list cần skill này
    pct: float     # % của số JD list


class OpportunityAggregate(BaseModel):
    total_scanned: int = 0
    total_passed: int = 0
    top_missing_skills: List[AggregateMissingSkill] = []


class OpportunityWindowResponse(BaseModel):
    user_id: str
    role: Optional[str] = None
    days: int
    items: List[OpportunityJDItem] = []
    aggregate: Optional[OpportunityAggregate] = None


# ─── Job Search portal (/jobs — Phase 1 + AI re-rank) ─────────────────────────

class FacetBucket(BaseModel):
    value: str
    count: int


class JobItem(BaseModel):
    jd_key: str
    title: str
    company: str = ""
    role: Optional[str] = None
    role_group: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    posted_date: str = ""
    url: Optional[str] = None
    source: Optional[str] = None
    skills: List[str] = []
    description_summary: Optional[str] = None
    is_expired: bool = False
    # Per-user application status (default "new" if not tracked)
    status: str = "new"
    # AI re-rank fields — only populated when ai=true & user has a CV
    match_score: Optional[float] = None
    matched_skills: List[str] = []
    missing_required: List[str] = []
    missing_preferred: List[str] = []
    blockers: List[str] = []
    skill_required_coverage: Optional[float] = None
    exp_fit: Optional[float] = None
    location_match: Optional[bool] = None
    work_mode_match: Optional[bool] = None
    match_summary: Optional[str] = None
    strengths: List[str] = []
    gaps: List[str] = []

class JobSearchResponse(BaseModel):
    items: List[JobItem] = []
    total: int = 0
    page: int = 1
    page_size: int = 20
    facets: Dict[str, List[FacetBucket]] = {}
    ai_applied: bool = False


class JobDetail(BaseModel):
    jd_key: str
    title: str
    company: str = ""
    role: Optional[str] = None
    role_group: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    posted_date: str = ""
    url: Optional[str] = None
    source: Optional[str] = None
    skills: List[str] = []
    skills_required: List[str] = []
    skills_preferred: List[str] = []
    description: Optional[str] = None
    description_summary: Optional[str] = None
    min_exp: Optional[int] = None
    max_exp: Optional[int] = None
    degree_required: Optional[str] = None
    is_expired: bool = False
    status: str = "new"
    # AI breakdown (optional)
    match_score: Optional[float] = None
    matched_skills: List[str] = []
    missing_required: List[str] = []
    missing_preferred: List[str] = []
    blockers: List[str] = []
    match_summary: Optional[str] = None
    strengths: List[str] = []
    gaps: List[str] = []


class CvGapResponse(BaseModel):
    role_group: Optional[str]
    seniority: Optional[str]
    has_skills: List[str]
    missing_skills: List[str]
    advice: Optional[str]


class ChatTurn(BaseModel):
    role: str   # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str = Field(..., max_length=500)
    history: List[ChatTurn] = []
    context_type: Optional[str] = "job_search"
    context_data: Optional[Dict] = None

class ChatResponse(BaseModel):
    reply: str
    jobs: List[JobItem] = []          # JobItem đã có sẵn
    filters_used: dict = {}
    total: int = 0
