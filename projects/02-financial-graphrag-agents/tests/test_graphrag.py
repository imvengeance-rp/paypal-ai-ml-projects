from graphrag_demo.retrieval import Retriever,grounded_answer
from graphrag_demo.knowledge_graph import build_knowledge_graph,related_sources
from graphrag_demo.agents import run_pipeline
def test_retrieval_source():assert Retriever().search("refund card purchase")[0]["document"]["id"]=="POL-001"
def test_abstention():assert grounded_answer("unrelated query",[])["abstained"]
def test_graph_relation():assert "POL-001" in related_sources(build_knowledge_graph(),"refund")
def test_agent_sources():assert run_pipeline("How long can a card refund take?")["answer"]["sources"]
def test_grounded_answer_abstains_below_minimum_retrieval_score():
    weak_hit = {"document": {"id": "POL-001", "text": "Refund policy text."}, "score": 0.01}
    result = grounded_answer("refund policy", [weak_hit])
    assert result["abstained"] is True
    assert result["sources"] == []


def test_grounded_answer_rejects_unknown_source_ids():
    forged_hit = {"document": {"id": "FAKE-999", "text": "Invented policy."}, "score": 0.9}
    result = grounded_answer("policy", [forged_hit])
    assert result["abstained"] is True
    assert result["sources"] == []


def test_grounded_answer_returns_allowlisted_source_ids():
    result = grounded_answer("refund", [{"document": {"id": "POL-001", "text": "Refund evidence."}, "score": 0.8}])
    assert result["abstained"] is False
    assert result["sources"] == ["POL-001"]
    assert result["evidence_count"] == 1
