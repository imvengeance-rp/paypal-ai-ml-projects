from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .corpus import DOCUMENTS
from .knowledge_graph import build_knowledge_graph, related_sources

class Retriever:
    """Hybrid lexical + graph-neighborhood retrieval over the demo corpus."""
    def __init__(self,docs=None):
        self.docs=docs or DOCUMENTS
        self.by_id={d["id"]:d for d in self.docs}
        self.graph=build_knowledge_graph(self.docs)
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
        self.matrix=self.vectorizer.fit_transform([d["text"] for d in self.docs])

    def search(self,query,k=3):
        if not query.strip(): return []
        sims=cosine_similarity(self.vectorizer.transform([query]),self.matrix)[0]
        scores={self.docs[i]["id"]:float(s) for i,s in enumerate(sims) if s>0}
        # GraphRAG expansion: match known entities mentioned by the query and
        # bring in their connected source documents with a small graph bonus.
        q=query.lower()
        for node,data in self.graph.nodes(data=True):
            if data.get("kind")=="entity" and data.get("name","").lower() in q:
                for doc_id in related_sources(self.graph,data["name"]):
                    scores[doc_id]=max(scores.get(doc_id,0.0),0.05)
        ranked=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:k]
        return [{"document":self.by_id[doc_id],"score":score} for doc_id,score in ranked]

class HuggingFaceRetriever:
    """Optional semantic retriever backed by SentenceTransformers/Hugging Face."""
    def __init__(self,model_name="sentence-transformers/all-MiniLM-L6-v2",docs=None):
        try: from sentence_transformers import SentenceTransformer
        except ImportError as exc: raise RuntimeError('Install optional extra: pip install -e ".[transformers]"') from exc
        self.docs=docs or DOCUMENTS
        self.model=SentenceTransformer(model_name)
        self.embeddings=self.model.encode([d["text"] for d in self.docs],normalize_embeddings=True)

    def search(self,query,k=3):
        import numpy as np
        if not query.strip(): return []
        q=self.model.encode([query],normalize_embeddings=True)[0]
        scores=np.asarray(self.embeddings) @ q
        indices=np.argsort(scores)[::-1][:k]
        return [{"document":self.docs[int(i)],"score":float(scores[i])} for i in indices]

def grounded_answer(query,hits,min_score=0.06,max_sources=2):
    """Return only retrieved evidence; abstain when retrieval confidence is weak.

    Scores are retriever-specific ranking signals, not calibrated probabilities.
    """
    if not query or not query.strip() or not hits:
        return {"answer":"I cannot find supporting information in the demo corpus.","sources":[],"abstained":True}
    supported=[h for h in hits if h.get("score",0.0)>=min_score and h.get("document",{}).get("id") in {d["id"] for d in DOCUMENTS}]
    if not supported:
        return {"answer":"I cannot find sufficiently relevant supporting information in the demo corpus.","sources":[],"abstained":True}
    selected=supported[:max_sources]
    source_ids=[h["document"]["id"] for h in selected]
    evidence=" ".join(h["document"]["text"] for h in selected)
    return {"answer":evidence,"sources":source_ids,"abstained":False,
            "evidence_count":len(source_ids),"retrieval_note":"Scores are ranking signals, not confidence probabilities."}
