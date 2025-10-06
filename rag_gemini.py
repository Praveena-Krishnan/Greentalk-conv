import os
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

# Load env vars
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

print("Available Gemini Models:\n")

# Call the list_models() function
for model in genai.list_models():
    # Check if the model supports the 'generateContent' method
    if 'generateContent' in model.supported_generation_methods:
        print(f"- {model.name}")

# Paths
ROOT = Path(__file__).resolve().parents[0]
INDEX_DIR = ROOT / "models" / "faiss_index"

# Embedding model
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Load FAISS + metadata
index = faiss.read_index(str(INDEX_DIR / "greentalk_index.faiss"))
with open(INDEX_DIR / "metadata.json", "r", encoding="utf-8") as f:
    METADATA = json.load(f)


def retrieve(query, k=3):
    """Retrieve top-k docs from FAISS."""
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)

    hits = []
    for idx in I[0]:
        if idx < len(METADATA):
            hits.append(METADATA[idx])
    return hits


def generate_with_gemini(query, context_chunks):
    """Use Gemini to generate the final answer."""
    context_text = "\n\n---\n\n".join(
        [f"Source: {c['source']}\nText: {c['text']}" for c in context_chunks]
    )

    prompt = f"""
You are GreenTalk — a climate-focused assistant.
Use the provided sources when possible. Cite them if relevant.
If the sources don’t fully cover the question, you may add your general knowledge.

QUESTION:
{query}

SOURCES:
{context_text}

ANSWER:
"""
    model = genai.GenerativeModel("gemini-2.5-flash-lite")
    resp = model.generate_content(prompt)
    return resp.text.strip()


def answer_query(query, k=3):
    """Full RAG pipeline."""
    hits = retrieve(query, k)
    answer = generate_with_gemini(query, hits)
    return {"answer": answer, "sources": [h["source"] for h in hits]}
