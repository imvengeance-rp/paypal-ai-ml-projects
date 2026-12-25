import os
def persist_demo_graph(graph):
    try:from neo4j import GraphDatabase
    except ImportError as exc:raise RuntimeError('Install with pip install -e ".[neo4j]"') from exc
    uri,user,password=(os.getenv(k) for k in ("NEO4J_URI","NEO4J_USER","NEO4J_PASSWORD"))
    if not all((uri,user,password)):raise RuntimeError("Set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD.")
    driver=GraphDatabase.driver(uri,auth=(user,password))
    try:
        with driver.session() as session:
            for node,data in graph.nodes(data=True):
                session.run("MERGE (n:PortfolioNode {id:$id}) SET n.kind=$kind,n.name=$name",id=node,kind=data.get("kind","unknown"),name=data.get("name",node))
            for a,b in graph.edges:
                session.run("MATCH (a:PortfolioNode {id:$a}),(b:PortfolioNode {id:$b}) MERGE (a)-[:MENTIONS]->(b)",a=a,b=b)
    finally:driver.close()