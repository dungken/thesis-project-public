"""Shared normalization helpers for the skill-learning pipeline & gate."""
import re

_VENDOR_PREFIX = re.compile(r"^(aws|amazon|azure|microsoft|google cloud|gcp|google)\s+", re.I)
_PARENS = re.compile(r"\s*\([^)]*\)")
_VERSION = re.compile(r"\s+v?\d+(\.\d+)*$")

VN_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
VN_CHARS |= {c.upper() for c in VN_CHARS}

# Vietnamese / generic stopwords that mark a "phrase, not a skill term".
STOPWORDS = [
    "công cụ", "kỹ năng", "thành thạo", "kinh nghiệm", "hiểu biết", "sử dụng",
    "lập trình tốt", "ngôn ngữ lập trình", "các lệnh", "tư duy", "khả năng",
    "quản lý mã nguồn", "cơ sở dữ liệu", "hệ điều hành", "phát triển",
    "knowledge of", "experience with", "ability to", "familiar with",
    "understanding of", "such as", "good knowledge",
]

VALID_TYPES = {"tech", "language", "soft", "methodology", "certification"}


def ws(s: str) -> str:
    """Collapse whitespace, lower — for grounding/substring checks."""
    return re.sub(r"\s+", " ", s or "").strip().lower()


def alnum(s: str) -> str:
    """Keep a-z 0-9 + # (C++/C# survive) — for skill-in-text checks."""
    return re.sub(r"[^a-z0-9+#]", "", (s or "").lower())


def norm_surface(s: str) -> str:
    """Strip parens/version/vendor prefix → canonical-ish surface key."""
    s = (s or "").strip()
    s = _PARENS.sub("", s)
    s = _VERSION.sub("", s)
    s = _VENDOR_PREFIX.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def is_vietnamese(s: str) -> bool:
    return any(c in VN_CHARS for c in (s or ""))


def skill_in_text(skill: str, text: str) -> bool:
    a = alnum(skill)
    return bool(a) and a in alnum(text)


def shape_ok(surface: str) -> bool:
    """A real skill term is short and free of descriptive stopwords."""
    s = (surface or "").strip()
    if len(s) < 2:
        return False
    if len(s.split()) > 4:           # full phrase, not a term
        return False
    low = s.lower()
    return not any(sw in low for sw in STOPWORDS)
