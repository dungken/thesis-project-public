import json
import logging
import os
import re
import threading
import time
from collections import deque
from typing import Optional, Any

from models.schemas import JobItem
from services import cv_store, engines
from services.job_search import search_jobs
from services.opportunity_window import score_jd_against_cv, _canon
from shared import groq_pool
from shared.auth import is_admin_user_id
from shared.llm_access import set_allow_openai

logger = logging.getLogger(__name__)

ROLE_GROUPS = [
    "web_application_development",
    "data_science_and_ai_machine_learning",
    "mobile_application_development",
    "project_management_technical_communication",
    "data_engineering",
    "software_testing_and_quality_assurance",
    "technical_architecture",
    "devops_and_site_reliability_sre",
    "it_executive_and_management",
    "systems_and_network_engineering_administration",
    "product_management",
    "embedded_systems",
    "cybersecurity",
    "core_enterprise_systems_development",
    "data_analytics_and_business_intelligence",
    "data_management_and_governance",
    "design_and_user_experience",
    "game_development",
    "cloud_computing",
    "it_support_and_helpdesk",
    "it_consulting_and_sales",
    "it_compliance_and_risk_management",
    "iot_and_robotics",
    "blockchain_development",
]

SENIORITIES = ["intern", "fresher", "junior", "mid", "senior", "lead"]
WORK_MODES = ["remote", "hybrid", "onsite"]

SYSTEM_PROMPT = f"""Bạn là trợ lý tìm việc IT ở VN. Từ câu hỏi của user, trích bộ lọc tìm kiếm và trả lời ngắn gọn, tự nhiên, thân thiện bằng TIẾNG VIỆT (VD: "Dạ, em đã lọc các việc làm ... giúp anh/chị đây ạ."). 
CHỈ trả về kết quả dạng JSON đúng schema sau (không in ra markdown hay văn bản nào khác):
{{
  "reply": "câu trả lời",
  "filters": {{
    "q": "từ khóa text hoặc null",
    "role_groups": ["<một hoặc nhiều giá trị trong danh sách hợp lệ>"],
    "seniorities": ["<danh sách hợp lệ>"],
    "work_modes": ["<danh sách hợp lệ>"],
    "locations": ["<hanoi, ho chi minh, da nang>"],
    "salary_min": <số nguyên vd 30000000 hoặc null>,
    "days": <số nguyên hoặc null>,
    "sort": "newest"
  }}
}}

Danh sách hợp lệ:
role_groups: {", ".join(ROLE_GROUPS)}
seniorities: {", ".join(SENIORITIES)}
work_modes: {", ".join(WORK_MODES)}

Quy tắc:
- Quy đổi lương "30 triệu"/"30tr" -> 30000000.
- KHÔNG tự suy diễn `role_groups` từ các công nghệ cụ thể (như react, java, .net, node). Nếu user tìm công nghệ cụ thể, hãy đặt vào `q` và để `role_groups` là rỗng `[]`. CHỈ điền `role_groups` nếu user thực sự gọi tên mảng chung chung (vd: "tìm việc web", "làm mobile").
- TỪ KHÓA `q`: CHỈ bao gồm tên công nghệ, kỹ năng, hoặc chức danh chuyên môn bằng tiếng Anh (vd: "java", "react", ".net c#", "javascript"). TUYỆT ĐỐI KHÔNG đưa các từ giao tiếp, từ nối tiếng Việt (vd: "tìm", "cho", "tôi", "job", "và", "nhé", "có") vào `q` vì sẽ làm sai lệch bộ máy tìm kiếm.
- "hà nội"/"hn" -> "hanoi", "hcm"/"sài gòn"/"hồ chí minh" -> "ho chi minh", "đà nẵng" -> "da nang".
"""

MARKET_INTEL_SYSTEM_PROMPT = """Bạn là chuyên gia phân tích thị trường IT tại VN. Hãy trả lời câu hỏi của người dùng dựa TRÊN dữ liệu JSON được cung cấp sau đây. Trả lời ngắn gọn, súc tích, tự nhiên bằng TIẾNG VIỆT.
Chỉ trả về kết quả dạng JSON đúng schema sau (không in ra văn bản nào khác):
{{
  "reply": "câu trả lời của bạn"
}}

Dữ liệu thị trường (JSON):
{context_data}
"""

CV_HEALTH_SYSTEM_PROMPT = """Bạn là chuyên gia tư vấn nghề nghiệp IT tại VN. Hãy phân tích điểm sức khỏe CV của người dùng dựa TRÊN dữ liệu JSON được cung cấp sau đây và trả lời câu hỏi của họ. Trả lời ngắn gọn, súc tích, có tính hành động bằng TIẾNG VIỆT.
Chỉ trả về kết quả dạng JSON đúng schema sau (không in ra văn bản nào khác):
{{
  "reply": "câu trả lời của bạn"
}}

Dữ liệu sức khỏe CV (JSON):
{context_data}
"""

# Shared groq_pool replaces the local Groq calling logic
def _is_enabled() -> bool:
    return groq_pool.is_available()

def _call_groq(messages: list, temperature: float = 0.2) -> Optional[dict]:
    return groq_pool.groq_post(
        messages=messages,
        temperature=temperature,
        response_format={"type": "json_object"},
        timeout=8.0,
    )


def parse_query(message: str, history: list[dict]) -> Optional[dict]:
    if not _is_enabled():
        return None
    
    # Giới hạn history 6 turn
    recent_history = history[-6:] if len(history) > 6 else history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + recent_history + [{"role": "user", "content": message}]
    
    parsed = _call_groq(messages)
    if parsed and "reply" in parsed and "filters" in parsed:
        return parsed
    return None

def fallback_parse(message: str) -> dict:
    """Fallback dùng regex thuần nếu Groq lỗi hoặc tắt."""
    text = message.lower()
    
    work_modes = []
    if re.search(r'\b(remote|từ xa|ở nhà)\b', text): work_modes.append("remote")
    if re.search(r'\b(hybrid|lai)\b', text): work_modes.append("hybrid")
    if re.search(r'\b(onsite|tại văn phòng)\b', text): work_modes.append("onsite")
    
    seniorities = []
    if "intern" in text or "thực tập" in text: seniorities.append("intern")
    if "fresher" in text or "mới ra trường" in text: seniorities.append("fresher")
    if "junior" in text: seniorities.append("junior")
    if "mid" in text: seniorities.append("mid")
    if "senior" in text: seniorities.append("senior")
    if "lead" in text: seniorities.append("lead")
    
    locations = []
    if re.search(r'\b(hcm|hồ chí minh|sài gòn)\b', text): locations.append("ho chi minh")
    if re.search(r'\b(hà nội|hn|hanoi)\b', text): locations.append("hanoi")
    if re.search(r'\b(đà nẵng|da nang|dn)\b', text): locations.append("da nang")
    
    salary_min = None
    salary_match = re.search(r'(\d+)\s*(triệu|tr|million|m)\b', text)
    if salary_match:
        salary_min = int(salary_match.group(1)) * 1_000_000
    
    role_groups = []
    if re.search(r'\b(backend|frontend|web)\b', text): role_groups.append("web_application_development")
    if re.search(r'\b(mobile|android|ios)\b', text): role_groups.append("mobile_application_development")
    if re.search(r'\b(data|ml|ai|machine learning)\b', text): role_groups.append("data_science_and_ai_machine_learning")
    if re.search(r'\b(devops|sre)\b', text): role_groups.append("devops_and_site_reliability_sre")
    if re.search(r'\b(qa|test|tester)\b', text): role_groups.append("software_testing_and_quality_assurance")
    if re.search(r'\b(security|bảo mật)\b', text): role_groups.append("cybersecurity")
    
    # Lọc bớt từ khóa giao tiếp tiếng Việt cho q
    stop_words = {"tìm", "việc", "job", "cho", "tôi", "và", "với", "có", "làm", "nhé", "ạ", "muốn", "fresher", "intern", "junior", "senior", "remote", "hybrid", "onsite", "hà", "nội", "hcm", "hồ", "chí", "minh"}
    q_words = [w for w in text.split() if w not in stop_words and len(w) > 1]
    q_val = " ".join(q_words) if q_words else None

    return {
        "reply": "Tôi đã tìm thấy một số công việc có thể phù hợp với bạn:",
        "filters": {
            "q": q_val,
            "role_groups": role_groups,
            "seniorities": seniorities,
            "work_modes": work_modes,
            "locations": locations,
            "salary_min": salary_min,
            "days": None,
            "sort": "relevance"
        }
    }

def handle_market_intel_chat(message: str, history: list[dict], context_data: dict) -> dict:
    if not _is_enabled():
        return {"reply": "Tính năng chat AI hiện đang tắt."}
    
    # summarize context_data to avoid context limits
    summary_data = {
        "kpis": context_data.get("kpis", {}),
        "top_premium": context_data.get("skill_premium", {}).get("top_premium", [])[:5],
        "top_skills": context_data.get("top_skills", [])[:10],
        "trending_up": context_data.get("skill_velocity", {}).get("trending_up", [])[:5]
    }
    
    prompt = MARKET_INTEL_SYSTEM_PROMPT.format(context_data=json.dumps(summary_data, ensure_ascii=False))
    
    recent_history = history[-6:] if len(history) > 6 else history
    messages = [{"role": "system", "content": prompt}] + recent_history + [{"role": "user", "content": message}]
    
    parsed = _call_groq(messages)
    if parsed and "reply" in parsed:
        return {"reply": parsed["reply"]}
    return {"reply": "Xin lỗi, tôi không thể phân tích dữ liệu thị trường lúc này."}

def handle_cv_health_chat(message: str, history: list[dict], context_data: dict) -> dict:
    if not _is_enabled():
        return {"reply": "Tính năng chat AI hiện đang tắt."}
    
    summary_data = {
        "score": context_data.get("score"),
        "role": context_data.get("role"),
        "dimensions": [{"name": d.get("name"), "score": d.get("score")} for d in context_data.get("dimensions", [])]
    }
    
    prompt = CV_HEALTH_SYSTEM_PROMPT.format(context_data=json.dumps(summary_data, ensure_ascii=False))
    
    recent_history = history[-6:] if len(history) > 6 else history
    messages = [{"role": "system", "content": prompt}] + recent_history + [{"role": "user", "content": message}]
    
    parsed = _call_groq(messages)
    if parsed and "reply" in parsed:
        return {"reply": parsed["reply"]}
    return {"reply": "Xin lỗi, tôi không thể phân tích sức khỏe CV lúc này."}

def chat(db, message: str, history: list[dict], user_id: Optional[str] = None, context_type: str = "job_search", context_data: Optional[dict] = None) -> dict:
    # Gate the paid OpenAI provider to admin for this whole request stack.
    set_allow_openai(is_admin_user_id(user_id))
    if context_type == "market_intel":
        return handle_market_intel_chat(message, history, context_data or {})
    elif context_type == "cv_health":
        return handle_cv_health_chat(message, history, context_data or {})
        
    parsed = parse_query(message, history) or fallback_parse(message)
    
    f = parsed.get("filters", {})
    # Filter role_groups strictly to valid ones
    rg = [r for r in f.get("role_groups") or [] if r in ROLE_GROUPS]
    
    items_raw, total, _ = search_jobs(
        db=db,
        q=f.get("q"),
        role_groups=rg if rg else None,
        seniorities=f.get("seniorities") or None,
        work_modes=f.get("work_modes") or None,
        locations=f.get("locations") or None,
        salary_min=f.get("salary_min"),
        days=f.get("days"),
        sort=f.get("sort", "relevance"),
        page=1,
        page_size=8,
    )
    
    items = []
    
    if user_id:
        cv = cv_store.get_cv(db, user_id)
        if cv:
            ontology = engines.get_ontology()
            cv_skills = [s["name"] for s in cv.skills_with_recency]
            cv_set = {_canon(s, ontology) for s in cv_skills}
            cv_work_set = {m.lower() for m in (cv.preferred_work_modes or [])}
            cv_years = cv.years_experience
            cv_location = cv.preferred_location
            
            for item in items_raw:
                jd_fields = {
                    "skills_required": item.get("skills_required") or [],
                    "skills_preferred": item.get("skills_preferred") or [],
                    "skills_canonical": item.get("skills") or [],
                    "min_exp": item.get("min_exp"),
                    "max_exp": item.get("max_exp"),
                    "location": item.get("location"),
                    "work_mode": item.get("work_mode"),
                }
                
                eval_result = score_jd_against_cv(
                    jd_fields=jd_fields,
                    cv_set=cv_set,
                    cv_years=cv_years,
                    cv_location=cv_location,
                    cv_work_set=cv_work_set,
                    ontology=ontology,
                )
                
                item_copy = dict(item)
                item_copy.update({
                    "match_score": eval_result["match_score"],
                    "skill_required_coverage": eval_result["skill_required_coverage"],
                    "exp_fit": eval_result["exp_fit"],
                    "location_match": eval_result["location_match"],
                    "work_mode_match": eval_result["work_mode_match"],
                    "matched_skills": eval_result["matched_skills"],
                    "missing_required": eval_result["missing_required"],
                    "missing_preferred": eval_result["missing_preferred"],
                    "blockers": eval_result["blockers"],
                })
                items.append(JobItem(**item_copy))
                
            items.sort(key=lambda x: (x.match_score or 0), reverse=True)
        else:
            items = [JobItem(**item) for item in items_raw]
    else:
        items = [JobItem(**item) for item in items_raw]
        
    reply = parsed.get("reply", "Tôi đã lọc được kết quả sau:")
    if total == 0:
        reply = "Tiếc quá, hiện tại tôi chưa tìm thấy công việc nào khớp chính xác với yêu cầu của bạn. Bạn thử thay đổi từ khóa hoặc mở rộng bộ lọc xem sao nhé!"

    return {
        "reply": reply,
        "jobs": items,
        "filters_used": f,
        "total": total,
    }


# ─── LLM Batch Job Ranking ─────────────────────────────────────────────────────

_LLM_RANKING_SYSTEM_PROMPT = """\
Bạn là chuyên gia tuyển dụng IT tại Việt Nam với 10 năm kinh nghiệm.
Nhiệm vụ: Đánh giá mức độ phù hợp giữa hồ sơ ứng viên và các JD, trả về JSON.

Chấm điểm từng JD theo 5 tiêu chí (mỗi tiêu chí 0-10):
(Lưu ý hệ thống: Đây chỉ là rubric ở tầng LLM để giải thích lý do khớp cho ứng viên, KHÔNG phải trọng số WSM dùng để tính điểm match gốc của hệ thống)
1. KỸ NĂNG KỸ THUẬT (40%): % kỹ năng bắt buộc của JD ứng viên đáp ứng,
   tính thêm độ mới của kỹ năng (dùng gần đây = điểm cao hơn).
2. DOMAIN / LĨNH VỰC (25%): Kinh nghiệm ngành nghề có khớp không?
   (fintech↔fintech = 10đ; hoàn toàn khác ngành = 2-3đ)
3. CẤP ĐỘ / SENIORITY (20%): Level của ứng viên có tương xứng với JD không?
   Over-qualified 1 bậc thì OK; under-qualified 2+ bậc thì phạt nặng.
4. CHẤT LƯỢNG KINH NGHIỆM (10%): Scale hệ thống đã làm (users, transactions),
   impact thực tế, ownership, leadership nếu có.
5. ĐIỀU KIỆN THỰC TẾ (5%): Địa điểm, work mode, mức lương có khớp?

Tính weighted_score = (skills*0.40 + domain*0.25 + level*0.20 + quality*0.10 + conditions*0.05) / 10

Trả về CHỈ JSON (không thêm text, markdown hay giải thích):
{
  "results": [
    {
      "jd_key": "...",
      "scores": {"skills": 8, "domain": 9, "level": 7, "quality": 8, "conditions": 10},
      "weighted_score": 0.84,
      "match_summary": "Tuyệt đối KHÔNG dùng văn mẫu chung chung. Phân tích CỤ THỂ 2-3 câu: gọi đích danh kỹ năng/công nghệ nào trong CV khớp với JD, và yếu tố nào còn thiếu (VD: 'Bạn mạnh về FastAPI, Python nhưng JD cần thêm kinh nghiệm thực tế về LLM').",
      "strengths": ["Liệt kê cụ thể tên công nghệ/kinh nghiệm có trong CV khớp JD"],
      "gaps": ["Liệt kê cụ thể kỹ năng/năm kinh nghiệm còn thiếu so với JD"]
    }
  ]
}
"""


def _build_cv_context(cv: object, extras: dict) -> str:
    """Build a concise but rich CV context string for LLM ranking."""
    lines = []
    lines.append(f"Vị trí mục tiêu: {getattr(cv, 'target_role', 'N/A')}")

    years = getattr(cv, 'years_experience', None)
    lines.append(f"Số năm kinh nghiệm: {years or 'Không rõ'}")

    seniority = extras.get("seniority")
    if seniority:
        lines.append(f"Cấp độ: {seniority}")

    past_titles = extras.get("past_job_titles") or []
    if past_titles:
        lines.append(f"Chức danh/Công ty cũ: {', '.join(str(t) for t in past_titles[:4])}")

    # Skills with recency info
    skills_raw = getattr(cv, 'skills_with_recency', []) or []
    skill_parts = []
    for s in skills_raw[:25]:
        name = s.get("name", "")
        year = s.get("last_used_year")
        skill_parts.append(f"{name}({year})" if year else name)
    if skill_parts:
        lines.append(f"Kỹ năng: {', '.join(skill_parts)}")

    # achievement_text contains summary + certifications (saved by frontend)
    achievement = extras.get("achievement_text") or ""
    if achievement:
        lines.append(f"Tóm tắt & Thành tích: {achievement[:600]}")

    loc = getattr(cv, 'preferred_location', None)
    if loc:
        lines.append(f"Địa điểm ưu tiên: {loc}")

    modes = getattr(cv, 'preferred_work_modes', None) or []
    if modes:
        lines.append(f"Work mode: {', '.join(modes)}")

    return "\n".join(lines)


def llm_rank_jobs(cv: object, jobs: list[dict], max_jobs: int = 15) -> list[dict]:
    """Semantically rank candidate jobs using a single LLM batch call.

    Args:
        cv:       CVRecord (or any object with the matching attributes).
        jobs:     List of job dicts (already structured-scored, sorted best-first).
        max_jobs: Maximum number of JDs to send to LLM (controls token usage).

    Returns:
        Same list with added keys: ``llm_score``, ``match_summary``,
        ``strengths``, ``gaps``.  Falls back to original order on error.
    """
    if not _is_enabled() or not jobs:
        return jobs

    extras = getattr(cv, "profile_extras", None) or {}
    cv_context = _build_cv_context(cv, extras)

    # Build compact JD descriptions
    jd_parts: list[str] = []
    for job in jobs[:max_jobs]:
        summary = (job.get("description_summary") or "")[:300]
        exp_range = f"{job.get('min_exp', '?')}-{job.get('max_exp', '?')} năm"
        jd_parts.append(
            f"[jd_key={job['jd_key']}]\n"
            f"  Vị trí: {job.get('title', '?')} | {job.get('company', '?')}\n"
            f"  Địa điểm: {job.get('location', '?')} | Mode: {job.get('work_mode', '?')}\n"
            f"  Kinh nghiệm: {exp_range} | Level: {job.get('seniority', '?')}\n"
            f"  Mô tả: {summary}"
        )

    user_msg = (
        f"=== HỒ SƠ ỨNG VIÊN ===\n{cv_context}\n\n"
        f"=== {len(jd_parts)} JD CẦN ĐÁNH GIÁ ===\n"
        + "\n\n".join(jd_parts)
    )

    messages = [
        {"role": "system", "content": _LLM_RANKING_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    try:
        # Use longer timeout for ranking (more tokens than a normal chat)
        result = groq_pool.groq_post(
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
            timeout=30.0,
        )
        if result is None:
            return jobs
    except Exception as e:
        logger.warning(f"llm_rank_jobs: LLM call failed ({e}), falling back to structured scores")
        return jobs

    # Build lookup map
    score_map: dict[str, dict] = {}
    for item in (result.get("results") or []):
        jd_key = item.get("jd_key")
        if jd_key:
            score_map[jd_key] = item

    # Annotate jobs with LLM output
    for job in jobs:
        llm = score_map.get(job["jd_key"], {})
        job["llm_score"]     = float(llm.get("weighted_score", 0.5))
        job["match_summary"] = llm.get("match_summary", "")
        job["strengths"]     = llm.get("strengths", [])
        job["gaps"]          = llm.get("gaps", [])

    return jobs

