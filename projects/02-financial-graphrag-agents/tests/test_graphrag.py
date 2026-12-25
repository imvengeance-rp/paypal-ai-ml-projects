from graphrag_demo.retrieval import Retriever,grounded_answer
from graphrag_demo.knowledge_graph import build_knowledge_graph,related_sources
from graphrag_demo.agents import run_pipeline
def test_retrieval_source():assert Retriever().search("refund card purchase")[0]["document"]["id"]=="POL-001"
def test_abstention():assert grounded_answer("unrelated query",[])["abstained"]
def test_graph_relation():assert "POL-001" in related_sources(build_knowledge_graph(),"refund")
def test_agent_sources():assert run_pipeline("How long can a card refund take?")["answer"]["sources"]