import pytest
from unittest.mock import patch, MagicMock
from services.cv_extractor import extract_entities
import json

def test_extract_cv_structured_success():
    # Giả lập response từ Groq API
    mock_response = """
    {
        "personal_info": {"full_name": "Test User"},
        "skills": [{"name": "Python", "category": "Tech"}],
        "experience": [{"title": "Backend Engineer", "company": "Tech", "years": 2}],
        "projects": [{"name": "Project A"}],
        "education": [{"degree": "Bachelor", "major": "Computer Science"}],
        "certifications": [{"name": "AWS"}]
    }
    """
    import os
    os.environ["CHAT_GROQ_API_KEY"] = "fake_key"
    with patch('services.cv_extractor.requests.post') as mock_post:
        mock_response_obj = MagicMock()
        mock_response_obj.json.return_value = {
            "choices": [{"message": {"content": mock_response}}]
        }
        mock_post.return_value = mock_response_obj
        
        result = extract_entities("My name is Test User. I know Python.")
        assert result is not None
        assert "personal_info" in result
        assert "Python" in str(result.get("skills", ""))
        assert len(result.get("experience", [])) == 1

def test_extract_cv_structured_invalid_json():
    # Giả lập response lỗi từ LLM
    mock_response = "I couldn't parse the CV."
    
    with patch('services.cv_extractor.requests.post') as mock_post:
        mock_response_obj = MagicMock()
        mock_response_obj.json.return_value = {
            "choices": [{"message": {"content": mock_response}}]
        }
        mock_post.return_value = mock_response_obj
        
        # Hàm extract_entities sẽ trả về empty result thay vì exception
        result = extract_entities("Invalid content")
        assert result["skills"] == []

def test_extract_cv_structured_empty_string():
    # Test text là None hoặc rỗng
    assert extract_entities("")["skills"] == []
    assert extract_entities(None)["skills"] == []
    assert extract_entities("   \n  ")["skills"] == []

def test_extract_cv_structured_no_api_key():
    import os
    if "CHAT_GROQ_API_KEY" in os.environ:
        del os.environ["CHAT_GROQ_API_KEY"]
    if "GEMINI_API_KEY" in os.environ:
        del os.environ["GEMINI_API_KEY"]
    
    # Hàm extract_entities sẽ sớm trả về _empty_result() và ghi log warning nếu ko có khóa API
    result = extract_entities("Some normal CV content here.")
    assert result["skills"] == []
    assert result["has_experience"] is False
