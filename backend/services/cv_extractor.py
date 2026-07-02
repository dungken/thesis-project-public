"""LLM-based CV entity extraction (replaces the bilingual mBERT NER service).

The original architecture ran a fine-tuned mBERT model to pull skills, titles,
degrees and dates out of CV text. That model needs a GPU/large RAM footprint
that doesn't fit Render's 512MB free tier, so the MVP delegates extraction to
Groq's Llama (free 30 req/min). Accuracy is comparable for the structured
fields we care about, and there's nothing to host.

Results are cached for an hour keyed by a hash of the CV text so a user
re-uploading the same file (or the UI re-rendering) doesn't burn quota.
"""
import hashlib
import json
import logging
import os
import time
from typing import Optional

import requests

from shared import groq_pool
from shared.llm_access import openai_allowed

logger = logging.getLogger(__name__)

_CACHE_TTL_SEC = 3600

# {content_hash: (expires_at_epoch, result_dict)}
_cache: dict[str, tuple[float, dict]] = {}

_SYSTEM_PROMPT = """Bạn là một bộ trích xuất thực thể (entity extractor) cho CV/hồ sơ ứng tuyển. 
Trích xuất thông tin từ văn bản CV và trả về DUY NHẤT một JSON object hợp lệ theo schema:
  "personal_info": {
    "full_name": "<tên đầy đủ or null>",
    "email": "<email or null>",
    "phone": "<sđt or null>",
    "location": "<địa chỉ/vị trí or null>",
    "github": "<github url or null>",
    "linkedin": "<linkedin url or null>",
    "youtube": "<youtube url or null>"
  },
  "summary": "<phần giới thiệu bản thân, trích xuất NGUYÊN VĂN 100%, KHÔNG CẮT XÉN or null>",
  "skills": [{"name": "<tên kỹ năng>", "category": "<Phân loại, ví dụ: Language, .NET Stack, Architecture, Database, v.v. hoặc 'Technical Skills'>", "last_used_year": <năm or null>}],
  "job_titles": ["<chức danh>"],
  "degrees": ["<bằng cấp>"],
  "major": "<chuyên ngành or null>",
  "years_experience": <số năm kinh nghiệm or null>,
  "seniority": "<intern|junior|mid|senior or null>",
  "target_role": "<vai trò mục tiêu, BẮT BUỘC suy ra, vd 'Backend Developer' | 'AI Engineer' | 'Data Engineer' ...>",
  "experience_rationale": "<1 câu NGẮN tiếng Việt giải thích cách ra years_experience + seniority: liệt kê job + thời lượng, vd 'Intern @A 6 tháng (2023) + Junior @B ~2 năm (2023–nay) ≈ 2.5 năm' or null>",
  "languages": [{"name": "<Tên ngôn ngữ>", "description": "<Mô tả chi tiết TOÀN BỘ TEXT GỐC (không tóm tắt, không cắt xén)>", "url": "<link chứng chỉ nếu có>"}],
  "experience": [{"company": "<công ty>", "title": "<chức danh>", "duration": "<thời gian>", "description": "<Mô tả công việc chi tiết TỪNG DÒNG, GỐC NHƯ VĂN BẢN (có chứa bullet points, url, link)>", "location": "<địa điểm nếu có>", "job_mode": "<Full-time|Freelance|Part-time|Contract|Internship or null>", "location_mode": "<On-site|Remote|Hybrid or null>", "team_size": "<kích thước team nếu có>", "is_nda": <true/false>, "skills": ["<danh sách các kỹ năng/công nghệ dùng trong job này>"], "links": [{"title": "<tiêu đề link>", "url": "<url>"}]}],
  "education": [{"school": "<trường>", "degree": "<bằng cấp>", "duration": "<thời gian>", "description": "<Chi tiết khóa học/mô tả>"}],
  "projects": [{"name": "<tên dự án, bao gồm url/link nếu có>", "role": "<vai trò cụ thể (Frontend, Backend, v.v)>", "technologies": ["<công nghệ chi tiết>"], "description": "<Mô tả chi tiết TỪNG DÒNG (có chứa link, kết quả)>"}],
  "certifications": [{"name": "<Tên chứng chỉ>", "organization": "<Tổ chức cấp>", "date": "<thời gian nếu có>", "description": "<Mô tả chi tiết>", "url": "<url/link chứng chỉ nếu có>"}],
  "has_summary": <true/false>,
  "has_education": <true/false>,
  "has_experience": <true/false>,
  "has_projects": <true/false>
}
Quy tắc QUAN TRỌNG:
- Chỉ trả JSON, không giải thích, không markdown.
- KHÔNG copy hoặc thêm thắt dữ liệu từ ví dụ mẫu vào kết quả của user. Mọi thông tin phải được lấy CHÍNH XÁC từ CV của user.
- KHÔNG ĐƯỢC LƯỢC BỎ HAY RÚT GỌN (summarize) thông tin. Trong các mục "summary", "description", "projects", "certifications", "languages", phải trích xuất GIỮ NGUYÊN VĂN CHI TIẾT TỪ ĐẦU TỚI CUỐI (tất cả các dòng bullet, tất cả các URL, link, ngày tháng). BẮT BUỘC GIỮ NGUYÊN các dấu markdown in đậm ** **. Tuyệt đối không tự ý viết lại hay tóm tắt.
- Riêng phần "description" của Experience/Projects: Bạn được phép loại bỏ duy nhất dòng liệt kê "Stack: ..." hoặc "Technologies: ..." ở đầu đoạn. CÁC ĐOẠN GIỚI THIỆU DỰ ÁN (nằm ngoài bullet point) BẮT BUỘC PHẢI GIỮ LẠI TOÀN BỘ. Khi gặp văn bản được bọc trong dấu gạch dưới `_` (VD: `_SST provides..._`), hãy GIỮ LẠI toàn bộ nội dung chữ, chỉ xóa ký tự `_` đi. Hãy đảm bảo mỗi đoạn văn hoặc bullet point nằm trên một dòng riêng biệt (`\n`).
- MỤC "skills": PHẢI TRÍCH XUẤT TOÀN BỘ CÁC KỸ NĂNG, CÔNG NGHỆ, FRAMEWORK, CƠ SỞ DỮ LIỆU, CÔNG CỤ (kể cả các công nghệ được nhắc đến trong phần Experience, Projects, hay "Other"). Không được bỏ sót bất kỳ framework hay công cụ nào (VD: .NET 9, Spring Boot, Node.js, CQRS, FastAPI, v.v.).
- PHÂN LOẠI experience / projects / certifications theo BẢN CHẤT của mục, KHÔNG theo việc ứng viên đặt nó ở section nào:
  • "experience" = VỊ TRÍ CÔNG VIỆC tại một NHÀ TUYỂN DỤNG (công ty/lab/tổ chức): có chức danh + giữ vị trí trong một khoảng thời gian. CHỈ đưa CHỨC DANH vào đây.
  • "projects" = MỘT SẢN PHẨM/HỆ THỐNG BẠN ĐÃ XÂY DỰNG (có mô tả đã làm gì + công nghệ): đồ án tốt nghiệp, bài tập lớn, dự án cá nhân/freelance/mã nguồn mở, VÀ cả sản phẩm làm ra trong lúc đi làm. QUY TẮC QUAN TRỌNG: nếu DƯỚI CÙNG MỘT nhà tuyển dụng có 1 chức danh + NHIỀU sản phẩm/đề tài, thì chức danh đặt vào "experience", còn TỪNG sản phẩm tách thành 1 phần tử riêng trong "projects" — TUYỆT ĐỐI không gộp mỗi sản phẩm thành 1 dòng "experience".
  • "certifications" = GIẢI THƯỞNG / DANH HIỆU / CHỨNG CHỈ / KẾT QUẢ THI (sự CÔNG NHẬN), KỂ CẢ khi có 1 dòng topic kèm theo (vd "3rd Prize – Scientific Research: <topic>", "ICPC Contestant", "JLPT N3"). KHÔNG biến một dòng giải thưởng/danh hiệu trơ thành "project"; nó chỉ là achievement. Chỉ tách thành project khi mục đó có MÔ TẢ THỰC SỰ ĐÃ XÂY DỰNG/TRIỂN KHAI thứ gì đó.
- MỤC "target_role": BẮT BUỘC suy ra (KHÔNG để null) — chọn vai trò khớp nhất với kỹ năng/kinh nghiệm trội nhất (vd "Backend Developer", "AI Engineer", "Data Engineer", "Frontend Developer", "Mobile Developer"...).
- MỤC "years_experience": Tính tổng số năm kinh nghiệm. Nếu ứng viên ghi thực tập sinh/sinh viên mới ra trường và không ghi rõ mốc thời gian làm việc để tính, hãy CHỦ ĐỘNG trả về `0.0` thay vì `null`.
- MỤC "experience_rationale": NGẮN GỌN 1 câu, nêu các job/mốc thời gian đã dùng để ra số năm và cấp bậc. KHÔNG bịa; nếu thiếu mốc thời gian thì ghi rõ "không đủ mốc thời gian để tính chính xác".
- MỤC "degrees": Cố gắng suy luận bằng cấp (VD: "IT graduate", "degree pending" -> "Cử nhân" hoặc "Kỹ sư").
- Tên kỹ năng dùng dạng chuẩn (vd: "JavaScript" không phải "js").
- last_used_year suy ra từ kinh nghiệm gần nhất dùng skill đó, để null nếu không rõ.
- Không bịa thông tin không có trong CV."""

_FEW_SHOT_USER = """Nguyễn Văn A — **Backend Developer**. Email: a@gmail.com. Sinh viên mới ra trường (IT graduate), đang tìm việc Fresher. Có kinh nghiệm thực tập ngắn hạn.
Từng làm tại Cty X vị trí Backend Intern. Địa điểm: Hà Nội. Part-time.
- Hỗ trợ fix bug hệ thống.
Thành tích:
- Đồ án tốt nghiệp: Xây dựng hệ thống quản lý sinh viên (Node.js, MongoDB). Đạt điểm 9.0.
- Giải ba Nghiên cứu khoa học cấp trường: Mô hình AI nhận diện giọng nói (Python, PyTorch).
Ngoại ngữ: English (IELTS 7.0. Đọc hiểu tài liệu kỹ thuật tốt)."""
_FEW_SHOT_ASSISTANT = json.dumps(
    {
        "personal_info": {
            "full_name": "Nguyễn Văn A",
            "email": "a@gmail.com",
            "phone": None,
            "location": None,
            "github": None,
            "linkedin": None,
            "youtube": None
        },
        "target_role": "Backend Developer",
        "target_role_group": "web_application_development",
        "summary": None,
        "skills": [
            {"name": "Node.js", "category": "Technical Skills", "last_used_year": None},
            {"name": "MongoDB", "category": "Technical Skills", "last_used_year": None},
            {"name": "Python", "category": "Technical Skills", "last_used_year": None},
            {"name": "PyTorch", "category": "Technical Skills", "last_used_year": None}
        ],
        "job_titles": ["Backend Developer", "Backend Intern"],
        "degrees": ["Cử nhân"],
        "major": None,
        "years_experience": 0.0,
        "seniority": "fresher",
        "experience_rationale": "Chỉ có Backend Intern part-time ngắn hạn + sinh viên mới ra trường, không có mốc thời gian rõ → 0 năm KN, cấp bậc fresher.",
        "languages": [
            {"name": "English", "description": "IELTS 7.0. Đọc hiểu tài liệu kỹ thuật tốt.", "url": None}
        ],
        "experience": [
            {
                "company": "Cty X",
                "title": "Backend Intern",
                "duration": None,
                "description": "- Hỗ trợ fix bug hệ thống.",
                "location": "Hà Nội",
                "job_mode": "Part-time",
                "location_mode": None,
                "team_size": None,
                "is_nda": False,
                "skills": [],
                "links": []
            }
        ],
        "education": [],
        "projects": [
            {
                "name": "Đồ án tốt nghiệp: Xây dựng hệ thống quản lý sinh viên",
                "role": None,
                "technologies": ["Node.js", "MongoDB"],
                "description": "Đạt điểm 9.0."
            },
            {
                "name": "Nghiên cứu khoa học cấp trường: Mô hình AI nhận diện giọng nói",
                "role": None,
                "technologies": ["Python", "PyTorch"],
                "description": "Giải ba Nghiên cứu khoa học cấp trường."
            }
        ],
        "certifications": [
            {
                "name": "Giải ba Nghiên cứu khoa học cấp trường",
                "organization": None,
                "date": None,
                "description": "Giải ba Nghiên cứu khoa học cấp trường: Mô hình AI nhận diện giọng nói (Python, PyTorch).",
                "url": None
            }
        ],
        "has_summary": False,
        "has_education": False,
        "has_experience": True,
        "has_projects": True,
    },
    ensure_ascii=False,
)


def _content_hash(text: str) -> str:
    return hashlib.sha256((text.strip() + _SYSTEM_PROMPT).encode("utf-8")).hexdigest()


def _empty_result() -> dict:
    return {
        "personal_info": {"full_name": None, "email": None, "phone": None, "location": None, "github": None, "linkedin": None, "youtube": None},
        "summary": None,
        "skills": [],
        "job_titles": [],
        "degrees": [],
        "major": None,
        "years_experience": None,
        "seniority": None,
        "target_role": None,
        "experience_rationale": None,
        "languages": [],
        "experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
        "has_summary": False,
        "has_education": False,
        "has_experience": False,
        "has_projects": False,
    }


def extract_entities(cv_text: str) -> dict:
    """Groq Llama → structured CV entities. Returns an empty-but-valid result
    if Groq is disabled or the call fails (never raises)."""
    cv_text = (cv_text or "").strip()
    if not cv_text:
        return _empty_result()

    # Include the provider tier in the key — admin (OpenAI gpt-4o) and everyone
    # else (gpt-4o-mini) produce different results for the same text.
    key = _content_hash(cv_text) + ("|oa" if openai_allowed() else "|free")
    now = time.time()
    cached = _cache.get(key)
    if cached and cached[0] > now:
        logger.info("cv_extractor: cache HIT")
        return cached[1]

    api_key = os.getenv("CHAT_GROQ_API_KEY")
    groq_model = os.getenv("CHAT_GROQ_MODEL", "llama-3.3-70b-versatile")
    ollama_model = os.getenv("OLLAMA_MODEL")
    use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"

    gemini_api_key = os.getenv("GEMINI_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

    if use_ollama:
        ollama_model = ollama_model or "qwen2.5:3b"
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        logger.info(f"cv_extractor: Using local Ollama with model {ollama_model} at {ollama_url}")
        payload = {
            "model": ollama_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _FEW_SHOT_USER},
                {"role": "assistant", "content": _FEW_SHOT_ASSISTANT},
                {"role": "user", "content": cv_text[:50000]},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192},
        }
        try:
            start_time = time.time()
            r = requests.post(ollama_url, json=payload, timeout=180.0)
            r.raise_for_status()
            content = r.json().get("message", {}).get("content", "")
            logger.info(f"cv_extractor: Ollama completed in {time.time() - start_time:.1f}s")
            parsed = json.loads(content) if content else {}
        except requests.exceptions.ConnectionError:
            logger.error(f"cv_extractor: Cannot connect to Ollama at {ollama_url}. If running in Docker, try setting OLLAMA_URL=http://host.docker.internal:11434/api/chat")
            return _empty_result()
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logger.warning("cv_extractor: Ollama call failed: %s", e)
            return _empty_result()
            
    # Admin (openai_allowed) gets the stronger paid OpenAI model FIRST — it
    # classifies experience/project/achievement + target_role markedly better.
    # Everyone else falls through to the free GitHub gpt-4o-mini path below.
    elif os.getenv("GITHUB_TOKEN") and not (openai_api_key and openai_allowed()):
        github_token = os.getenv("GITHUB_TOKEN")
        github_model = os.getenv("GITHUB_MODEL", "gpt-4o-mini")
        logger.info(f"cv_extractor: Using GitHub Models API with model {github_model}")
        payload = {
            "model": github_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _FEW_SHOT_USER},
                {"role": "assistant", "content": _FEW_SHOT_ASSISTANT},
                {"role": "user", "content": cv_text[:50000]},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {github_token}",
            "Content-Type": "application/json"
        }
        try:
            start_time = time.time()
            r = requests.post("https://models.inference.ai.azure.com/chat/completions", json=payload, headers=headers, timeout=180.0)
            r.raise_for_status()
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            logger.info(f"cv_extractor: GitHub Models completed in {time.time() - start_time:.1f}s")
            parsed = json.loads(content) if content else {}
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logger.warning("cv_extractor: GitHub Models call failed: %s", e)
            return _empty_result()
            
    elif openai_api_key and openai_allowed():
        openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        logger.info(f"cv_extractor: Using OpenAI API with model {openai_model}")
        payload = {
            "model": openai_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _FEW_SHOT_USER},
                {"role": "assistant", "content": _FEW_SHOT_ASSISTANT},
                {"role": "user", "content": cv_text[:50000]},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {openai_api_key}",
            "Content-Type": "application/json"
        }
        try:
            start_time = time.time()
            r = requests.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers, timeout=180.0)
            r.raise_for_status()
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            logger.info(f"cv_extractor: OpenAI completed in {time.time() - start_time:.1f}s")
            parsed = json.loads(content) if content else {}
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logger.warning("cv_extractor: OpenAI call failed: %s", e)
            return _empty_result()
            
    elif gemini_api_key:
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        logger.info(f"cv_extractor: Using Google Gemini API with model {gemini_model}")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [
                {"role": "user", "parts": [{"text": _FEW_SHOT_USER}]},
                {"role": "model", "parts": [{"text": _FEW_SHOT_ASSISTANT}]},
                {"role": "user", "parts": [{"text": cv_text[:50000]}]}
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json"
            }
        }
        try:
            start_time = time.time()
            r = requests.post(url, json=payload, timeout=60.0)
            r.raise_for_status()
            content = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            logger.info(f"cv_extractor: Gemini completed in {time.time() - start_time:.1f}s")
            parsed = json.loads(content) if content else {}
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logger.warning("cv_extractor: Gemini call failed: %s", e)
            return _empty_result()
            
    elif openrouter_api_key:
        openrouter_model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
        logger.info(f"cv_extractor: Using OpenRouter API with model {openrouter_model}")
        payload = {
            "model": openrouter_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _FEW_SHOT_USER},
                {"role": "assistant", "content": _FEW_SHOT_ASSISTANT},
                {"role": "user", "content": cv_text[:50000]},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {openrouter_api_key}",
            "HTTP-Referer": "http://localhost:5002",
            "X-Title": "CV Assistant",
            "Content-Type": "application/json"
        }
        try:
            start_time = time.time()
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers, timeout=60.0)
            r.raise_for_status()
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            logger.info(f"cv_extractor: OpenRouter completed in {time.time() - start_time:.1f}s")
            parsed = json.loads(content) if content else {}
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logger.warning("cv_extractor: OpenRouter call failed: %s", e)
            return _empty_result()

    else:
        if not groq_pool.is_available() and not api_key:
            logger.warning("cv_extractor: no API key provided (Groq/OpenAI/etc) and USE_OLLAMA is false — returning empty result")
            return _empty_result()
        
        # Use shared pool for rotation and rate limiting
        parsed = groq_pool.groq_post(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _FEW_SHOT_USER},
                {"role": "assistant", "content": _FEW_SHOT_ASSISTANT},
                {"role": "user", "content": cv_text[:50000]},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
            timeout=15.0,
        )
        if parsed is None:
            logger.warning("cv_extractor: Groq call failed via pool")
            return _empty_result()

    result = _normalize(parsed)
    _cache[key] = (now + _CACHE_TTL_SEC, result)
    return result


def _normalize(parsed: dict) -> dict:
    """Coerce the LLM output into the documented shape with safe defaults."""
    out = _empty_result()
    if not isinstance(parsed, dict):
        return out

    skills = []
    for s in parsed.get("skills") or []:
        if isinstance(s, dict) and s.get("name"):
            skills.append({"name": str(s["name"]), "category": str(s.get("category") or "Technical Skills"), "last_used_year": s.get("last_used_year")})
        elif isinstance(s, str) and s:
            skills.append({"name": s, "category": "Technical Skills", "last_used_year": None})
    out["skills"] = skills

    out["job_titles"] = list(dict.fromkeys(str(t) for t in (parsed.get("job_titles") or []) if t))
    out["degrees"] = list(dict.fromkeys(str(d) for d in (parsed.get("degrees") or []) if d))
    out["major"] = parsed.get("major") or None
    out["seniority"] = parsed.get("seniority") or None
    out["target_role"] = parsed.get("target_role") or None
    out["experience_rationale"] = parsed.get("experience_rationale") or None

    ye = parsed.get("years_experience")
    if isinstance(ye, (int, float)):
        out["years_experience"] = float(ye)
    elif out["seniority"] in ("fresher", "intern", "junior"):
        out["years_experience"] = 0.0
        
    out["summary"] = parsed.get("summary") or None
    
    import re
    
    def clean_description(desc: str) -> str:
        if not desc:
            return desc
        lines = desc.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Remove isolated _NDA_ or NDA
            if line in ("_NDA_", "NDA", "- NDA", "• NDA"):
                continue
            # Remove "Stack: ..." line
            if re.match(r'^[\*\s]*(Stack|Technologies|Tech Stack):.*', line, re.IGNORECASE):
                continue
            # Remove lines that are just "Live Demo" or "Source Code" (often left behind from links)
            clean_lower = line.lower().strip('*_ -•')
            if clean_lower in ("live demo", "source code", "live demo source code", "source code live demo"):
                continue
            # Remove leading/trailing underscores (italics)
            if line.startswith('_') and line.endswith('_'):
                line = line[1:-1].strip()
            # If the line starts with a stray asterisk, remove it (unless it's a bold marker ** or bullet *)
            if line.startswith('*') and not line.startswith('**') and not line.startswith('* '):
                line = line[1:].strip()
            cleaned_lines.append(line)
        return '\n'.join(cleaned_lines)

    experience = parsed.get("experience") or []
    exp_titles = set()
    for exp in experience:
        title_key = (str(exp.get("title", "")) + str(exp.get("company", ""))).strip().lower()
        exp_titles.add(title_key)
        if exp.get("description"):
            exp["description"] = clean_description(exp["description"])
    out["experience"] = experience
    
    projects = []
    for proj in parsed.get("projects") or []:
        # Deduplicate: if a project was already parsed as an experience, skip it
        title_key = (str(proj.get("title", "")) + str(proj.get("company", ""))).strip().lower()
        if title_key in exp_titles:
            continue
            
        if proj.get("description"):
            proj["description"] = clean_description(proj["description"])
        projects.append(proj)
    out["projects"] = projects
    
    out["education"] = parsed.get("education") or []
    out["certifications"] = parsed.get("certifications") or []
    out["languages"] = parsed.get("languages") or []
    
    pi = parsed.get("personal_info") or {}
    out["personal_info"] = {
        "full_name": pi.get("full_name"),
        "email": pi.get("email"),
        "phone": pi.get("phone"),
        "location": pi.get("location"),
        "github": pi.get("github"),
        "linkedin": pi.get("linkedin"),
        "youtube": pi.get("youtube"),
    }

    for flag in ("has_summary", "has_education", "has_experience", "has_projects"):
        out[flag] = bool(parsed.get(flag, False))

    return out
