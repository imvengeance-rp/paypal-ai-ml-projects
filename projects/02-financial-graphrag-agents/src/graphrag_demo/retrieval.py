from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .corpus import DOCUMENTS
class Retriever:
    def __init__(self,docs=None):
        self.docs=docs or DOCUMENTS; self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
        self.matrix=self.vectorizer.fit_transform([d["text"] for d in self.docs])
    def search(self,query,k=3):
        if not query.strip(): return []
        sims=cosine_similarity(self.vectorizer.transform([query]),self.matrix)[0]
        ranked=sorted(enumerate(sims),key=lambda x:x[1],reverse=True)[:k]
        return [{"document":self.docs[i],"score":float(s)} for i,s in ranked if s>0]
def grounded_answer(query,hits):
    if not hits: return {"answer":"I cannot find supporting information in the demo corpus.","sources":[],"abstained":True}
    return {"answer":" ".join(h["document"]["text"] for h in hits[:2]),"sources":[h["document"]["id"] for h in hits[:2]],"abstained":False}