from services.chat_assistant import fallback_parse

def test_fallback_parse_basic():
    msg = "tìm job backend remote lương trên 30 triệu ở HCM"
    parsed = fallback_parse(msg)
    
    filters = parsed["filters"]
    assert "web_application_development" in filters["role_groups"]
    assert "remote" in filters["work_modes"]
    assert "ho chi minh" in filters["locations"]
    assert filters["salary_min"] == 30000000

def test_fallback_parse_seniority():
    msg = "junior devops tại hà nội"
    parsed = fallback_parse(msg)
    
    filters = parsed["filters"]
    assert "devops_and_site_reliability_sre" in filters["role_groups"]
    assert "junior" in filters["seniorities"]
    assert "hanoi" in filters["locations"]
