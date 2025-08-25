import os
from fastapi import FastAPI, HTTPException
from retriever import load_index, search

app = FastAPI(title="DocBot Starter", version="0.1.0")

INDEX_DIR = os.environ.get("INDEX_DIR", "index")
INDEX, METAS = load_index(INDEX_DIR)

@app.get("/health")
def health():
    ok = INDEX is not None and METAS is not None
    return {"status": "ok" if ok else "no_index", "chunks": len(METAS) if METAS else 0}

@app.post("/ask")
def ask(req: dict):
    global INDEX, METAS
    if INDEX is None or METAS is None:
        raise HTTPException(status_code=400, detail="No index found. Run ingestion first.")
    query = req["query"]
    hits = search(INDEX, METAS, query, k=req.get("top_k", 5))
    return {"answer": " ".join([h["text"] for h in hits]), "citations": hits}
