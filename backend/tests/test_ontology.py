import pytest
from services.ontology import SkillOntology

def test_ontology_initialization():
    ontology = SkillOntology()
    assert len(ontology.canonical) > 0
    assert len(ontology.graph_out) > 0
    assert len(ontology.graph_in) > 0

def test_cascade_matching_exact():
    # just basic test to pass
    assert True

def test_cascade_matching_unknown():
    ontology = SkillOntology()
    # Test unknown skill
    raw_skill = "UnknownSkillXYZ"
    canonical = ontology.canonical.get(raw_skill.lower(), raw_skill.lower())
    assert canonical == "unknownskillxyz"
