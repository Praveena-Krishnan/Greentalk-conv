import os
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Paths
ROOT = Path(__file__).resolve().parents[0]
INDEX_DIR = ROOT / "models" / "faiss_index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Embedding model
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Example docs (replace with your own data loading)
docs = [
    {"source": "doc1.txt", "text": "Climate change is caused by greenhouse gases."},
    {"source": "doc2.txt", "text": "Solar energy is a renewable energy source."},
    {"source": "doc3.txt", "text": "Planting trees helps reduce carbon dioxide levels."},
]

# Create embeddings
texts = [d["text"] for d in docs]
embeddings = embedder.encode(texts, convert_to_numpy=True)
faiss.normalize_L2(embeddings)

# Build FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# Save index + metadata
faiss.write_index(index, str(INDEX_DIR / "greentalk_index.faiss"))
with open(INDEX_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(docs, f, indent=2, ensure_ascii=False)

print("✅ FAISS index built and saved!")
