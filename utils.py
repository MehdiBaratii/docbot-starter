import os
from typing import List
import re

def read_text_from_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".md", ".txt"]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        parts = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            parts.append(f"[page {i+1}]\n{text}")
        return "\n".join(parts)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 250) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        cut = end - start
        chunk = text[start:start+cut].strip()
        if chunk:
            chunks.append(chunk)
        start = start + cut - overlap
        if start >= n:
            break
    return chunks

def discover_files(root: str):
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in [".md", ".txt", ".pdf"]:
                yield os.path.join(dirpath, name)
