"""CV router — saved-CV state, LLM entity extraction, and file upload.

`user_id` always comes from the JWT, never from the request body/query, so a
user can only ever read or write their own CV.
"""
import io
import logging

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from models.schemas import CVUpsertRequest, CVUpsertResponse
from services import cv_extractor, cv_store, engines
from services.pdf_generator import generate_cv_pdf
from shared.auth import get_current_user, is_admin
from shared.db_session import get_db
from shared.llm_access import set_allow_openai
from shared.ratelimit import limiter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/skills/cv", tags=["cv"])

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_TEXT_CHARS = 50_000


class ExtractRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_CHARS)


@router.get("/list")
def list_my_cvs(user=Depends(get_current_user), db=Depends(get_db)):
    """List the user's saved CVs (newest first) for the history UI. Lightweight —
    no full_cv blob; fetch that per doc via GET /me?doc_id=..."""
    return {"cvs": cv_store.list_cvs(db, user["user_id"])}


@router.get("/me")
def get_saved_cv(doc_id: str = "default", user=Depends(get_current_user), db=Depends(get_db)):
    """Return saved CV config so the frontend can prefill the form. 404 if the
    user has never upserted this doc."""
    cv = cv_store.get_cv(db, user["user_id"], doc_id)
    if cv is None:
        raise HTTPException(status_code=404, detail="No CV saved")
    extras = cv.profile_extras or {}
    return {
        "user_id": cv.user_id,
        "doc_id": cv.doc_id,
        "target_role": cv.target_role,
        "years_experience": cv.years_experience,
        "preferred_location": cv.preferred_location,
        "preferred_work_modes": cv.preferred_work_modes or [],
        "seniority": extras.get("seniority"),
        "skill_count": len(cv.skills_with_recency or []),
        "updated_at": cv.updated_at.isoformat() if cv.updated_at else None,
        "name": cv.name,
        "full_cv": cv.full_cv or {},
    }


@router.post("/me", response_model=CVUpsertResponse)
@limiter.limit("5/minute")
def upsert_cv(
    request: Request,
    body: CVUpsertRequest,
    background_tasks: BackgroundTasks,
    doc_id: str = "default",
    user=Depends(get_current_user),
    db=Depends(get_db),
):
    """Insert/update the user's CV (per doc_id), then trigger a background Freshness recompute."""
    user_id = user["user_id"]  # authoritative — ignore body.user_id
    skills = [s.dict() for s in body.skills]
    extras: dict = {}
    for key in (
        "seniority", "past_job_titles", "num_projects", "project_skill_counts",
        "degree", "major", "achievement_text", "language_text",
        "has_contact", "has_summary", "has_education",
        "has_experience", "has_skills", "has_projects",
    ):
        val = getattr(body, key, None)
        if val is not None:
            extras[key] = val
    rec = cv_store.upsert_cv(
        db, user_id, body.target_role, skills,
        years_experience=body.years_experience,
        preferred_location=body.preferred_location,
        preferred_work_modes=body.preferred_work_modes,
        profile_extras=extras if extras else None,
        doc_id=doc_id,
        name=body.name,
        full_cv=body.full_cv,
    )
    background_tasks.add_task(engines.recompute_freshness_bg, user_id, doc_id)
    return CVUpsertResponse(
        user_id=rec.user_id, target_role=rec.target_role,
        skill_count=len(rec.skills_with_recency),
        updated_at=rec.updated_at.isoformat(),
        recompute_scheduled=True,
    )


@router.delete("/me")
@limiter.limit("10/minute")
def delete_saved_cv(request: Request, doc_id: str = "default", user=Depends(get_current_user), db=Depends(get_db)):
    """Delete the authenticated user's stored CV for `doc_id` (+ derived Freshness history).
    Idempotent: returns deleted=False if there was nothing to delete."""
    deleted = cv_store.delete_cv(db, user["user_id"], doc_id)
    return {"deleted": deleted, "user_id": user["user_id"], "doc_id": doc_id}


@router.post("/extract")
@limiter.limit("3/minute")
def extract_from_text(request: Request, body: ExtractRequest, user=Depends(get_current_user)):
    """Run Groq entity extraction over raw CV text."""
    set_allow_openai(is_admin(user))
    return cv_extractor.extract_entities(body.text)


@router.post("/upload")
@limiter.limit("3/minute")
async def upload_cv(
    request: Request,
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    """Accept a PDF/DOCX/TXT CV, extract its text, then run Groq extraction."""
    set_allow_openai(is_admin(user))
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 5MB)")

    try:
        text = _extract_text(file.filename or "", raw)
    except ValueError as e:
        if str(e) == "PDF_TOO_LONG":
            raise HTTPException(status_code=422, detail="File PDF quá dài (tối đa 5 trang). Vui lòng upload CV hợp lệ.")
        raise HTTPException(status_code=422, detail="Could not extract text from file")

    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from file")

    if len(text) > 10000:
        raise HTTPException(status_code=422, detail="Nội dung quá dài đối với một CV (tối đa ~10.000 ký tự). Vui lòng upload CV ngắn gọn hơn.")

    import re
    text_lower = text.lower()
    
    # 1. Check for standard CV section headers
    # We look for at least 2 distinct CV headers to pass this check
    header_patterns = [
        r"\b(kinh nghiệm|experience)\b",
        r"\b(kỹ năng|skills)\b",
        r"\b(học vấn|education)\b",
        r"\b(dự án|projects?)\b",
        r"\b(mục tiêu|summary|objective)\b",
        r"\b(chứng chỉ|certifications?)\b",
        r"\b(cv|resume)\b"
    ]
    header_matches = sum(1 for p in header_patterns if re.search(p, text_lower))
    
    # 2. Check for bullet points (common in CVs)
    bullet_count = len(re.findall(r"(?m)^[\s]*[-•*]", text))
    
    # 3. Check for years (e.g., 2015, 2023)
    year_count = len(re.findall(r"\b20[0-2][0-9]\b", text))
    
    # Heuristic Score Logic
    score = 0
    if header_matches >= 2:
        score += 2
    elif header_matches == 1:
        score += 1
        
    if bullet_count >= 3:
        score += 1
        
    if year_count >= 1:
        score += 1
        
    if score < 2:
        raise HTTPException(
            status_code=422, 
            detail="Tài liệu không giống CV hợp lệ. CV cần có các mục rõ ràng (Kinh nghiệm, Kỹ năng, Học vấn...) và định dạng phù hợp."
        )

    logger.info(f"==== EXTRACTED TEXT FROM PDF ====\n{text[:5000]}\n=================================")

    entities = cv_extractor.extract_entities(text[:MAX_TEXT_CHARS])
    
    logger.info(f"==== EXTRACTED ENTITIES ====\n{entities.get('languages', [])}\n============================")
    
    return {"filename": file.filename, "entities": entities}


def _extract_text(filename: str, raw: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import fitz
        import pymupdf4llm

        doc = fitz.open(stream=raw, filetype="pdf")
        if len(doc) > 5:
            raise ValueError("PDF_TOO_LONG")
            
        md_text = pymupdf4llm.to_markdown(doc)
        
        # Manually extract links because pymupdf4llm sometimes misses floating URI annotations
        extracted_urls = set()
        for page in doc:
            for link in page.get_links():
                uri = link.get("uri")
                if uri and uri.startswith("http"):
                    extracted_urls.add(uri)
                    
        if extracted_urls:
            md_text += "\n\n--- HỆ THỐNG TRÍCH XUẤT CÁC URL TÌM THẤY TRONG PDF ---\n"
            for url in extracted_urls:
                md_text += f"- {url}\n"
                
        return md_text
    if name.endswith(".docx"):
        import docx

        doc = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    # Fallback: treat as UTF-8 text.
    try:
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""

@router.post("/generate-pdf")
@limiter.limit("5/minute")
async def generate_pdf(request: Request, cv_data: dict, user=Depends(get_current_user)):
    """Generate an ATS-compliant PDF from structured CV data."""
    import urllib.parse
    logger.info("Generating ATS-compliant PDF CV")

    pdf_bytes = generate_cv_pdf(cv_data)
    if pdf_bytes is None:
        raise HTTPException(
            status_code=500,
            detail="PDF generation failed. Ensure fpdf2 is installed."
        )

    name = cv_data.get("personal_info", {}).get("full_name", "cv").replace(" ", "_").lower()
    if not name:
        name = "cv"
    filename = f"{name}_cv.pdf"
    
    safe_filename = urllib.parse.quote(filename)

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{safe_filename}"}
    )
