from fastapi import FastAPI
from pydantic import BaseModel,Field
from .agents import run_pipeline
app=FastAPI(title="Financial GraphRAG Demo")
class Query(BaseModel):question:str=Field(min_length=3,max_length=1000)
@app.get("/health")
def health():return {"status":"ok","service":"financial-graphrag-demo"}
@app.post("/query")
def query(q:Query):return run_pipeline(q.question)