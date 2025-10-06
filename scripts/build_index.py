# scripts/build_index.py
import os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import json
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
TXT_DIR = ROOT / "data" / "extracted_text"
INDEX_DIR = ROOT / "models" / "faiss_index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # small and fast
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# chunking params
CHUNK_SIZE = 800  # characters
CHUNK_OVERLAP = 200

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + size, L)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = max(end - overlap, end)
    return chunks

def main():
    # gather all docs
    docs = []
    for p in TXT_DIR.iterdir():
        if p.suffix.lower() == ".txt":
            text = p.read_text(encoding="utf-8")
            chunks = chunk_text(text)
            for c in chunks:
                docs.append({"source": p.name, "text": c})

    print(f"Total chunks: {len(docs)}")

    # compute embeddings
    texts = [d["text"] for d in docs]
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # cosine works with normalized vectors; we'll normalize
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, str(INDEX_DIR / "greentalk_index.faiss"))

    # store metadata
    with open(INDEX_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    print("Index saved to:", INDEX_DIR)

if __name__ == "__main__":
    main()
