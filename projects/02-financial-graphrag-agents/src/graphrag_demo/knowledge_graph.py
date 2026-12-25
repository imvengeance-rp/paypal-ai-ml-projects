import networkx as nx
from .corpus import DOCUMENTS
def build_knowledge_graph(docs=None):
    g=nx.Graph()
    for d in docs or DOCUMENTS:
        doc="doc:"+d["id"];g.add_node(doc,kind="document",text=d["text"])
        for entity in d["entities"]:
            node="entity:"+entity.lower();g.add_node(node,kind="entity",name=entity);g.add_edge(doc,node,relation="mentions")
    return g
def related_sources(g,entity):
    node="entity:"+entity.lower()
    if node not in g:return []
    return sorted(n[4:] for n in g.neighbors(node) if n.startswith("doc:"))