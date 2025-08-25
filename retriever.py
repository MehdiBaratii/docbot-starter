from typing import List, Dict, Any, Tuple
import numpy as np

_sentence_model = None
def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        _sentence_model = SentenceTransformer(model_name)
    return _sentence_model

def build_faiss_index(embeddings: np.ndarray):
    import faiss
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings)
    index.add(embeddings.astype("float32"))
    return index

def save_index(index, out_dir: str, metadatas: List[Dict[str, Any]]):
    import faiss, os, json
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, "index.faiss"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(metadatas, f, ensure_ascii=False, indent=2)

def load_index(index_dir: str):
    import faiss, json, os
    idx_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "meta.json")
    if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
        return None, None
    index = faiss.read_index(idx_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadatas = json.load(f)
    return index, metadatas

def embed_texts(texts: List[str]):
    model = get_embedder()
    vecs = model.encode(texts, batch_size=64, show_progress_bar=False)
    return np.array(vecs, dtype="float32")

def search(index, metadatas, query: str, k: int = 5):
    import faiss
    model = get_embedder()
    q = model.encode([query], show_progress_bar=False)
    q = np.array(q, dtype="float32")
    faiss.normalize_L2(q)
    D, I = index.search(q, k)
    hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        meta = metadatas[idx]
        hits.append({
            "score": float(score),
            "text": meta["text"],
            "doc_path": meta["doc_path"],
            "doc_title": meta.get("doc_title"),
            "location": meta.get("location"),
        })
    return hits
