import os
import argparse
from utils import discover_files, read_text_from_path, chunk_text
from retriever import embed_texts, build_faiss_index, save_index

def ingest(data_dir: str, out_dir: str = "index"):
    files = list(discover_files(data_dir))
    if not files:
        raise SystemExit(f"No supported files found in {data_dir}")

    texts = []
    metadatas = []

    for path in files:
        raw = read_text_from_path(path)
        title = os.path.splitext(os.path.basename(path))[0]
        chunks = chunk_text(raw)
        for i, ch in enumerate(chunks):
            texts.append(ch)
            metadatas.append({
                "doc_path": path,
                "doc_title": title,
                "location": f"chunk_{i+1}",
                "text": ch
            })

    vecs = embed_texts(texts)
    index = build_faiss_index(vecs)
    save_index(index, out_dir, metadatas)
    print(f"Saved index to {out_dir}: {len(texts)} chunks.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="index")
    args = ap.parse_args()
    ingest(**vars(args))
