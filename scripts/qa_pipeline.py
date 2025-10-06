# scripts/qa_pipeline.py

import os
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Root path
ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "models" / "faiss_index"

# Embedding model
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Load FAISS index + metadata
index = faiss.read_index(str(INDEX_DIR / "greentalk_index.faiss"))
with open(INDEX_DIR / "metadata.json", "r", encoding="utf-8") as f:
    METADATA = json.load(f)

# Backend choice
GEN_BACKEND = os.getenv("GEN_BACKEND", "OPENAI")  # default = OPENAI

# OpenAI client (new SDK)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

# Local model setup (lazy load)
LOCAL_MODEL_NAME = "google/flan-t5-small"
tok, model = None, None


def ensure_local_model():
    """Lazy load Flan-T5 when needed."""
    global tok, model
    if tok is None or model is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_MODEL_NAME)


def retrieve(query, k=3):
    """Retrieve top-k chunks from FAISS index."""
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    hits = []
    for idx in I[0]:
        if idx < len(METADATA):
            hits.append(METADATA[idx])
    return hits


def generate_with_openai(query, context_chunks):
    """Use OpenAI GPT models to generate answer (hybrid mode)."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")

    context_text = "\n\n---\n\n".join(
        [f"Source: {c['source']}\nText: {c['text']}" for c in context_chunks]
    )

    prompt = f"""You are GreenTalk — a helpful assistant that answers climate-related questions.
You have access to retrieved sources, but you may also use your own knowledge when helpful. 
Always prefer the provided sources when possible, and cite them in your answer. 
If the sources are not enough, you can still give a general answer without making things up.

QUESTION:
{query}

SOURCES:
{context_text}

Now provide a helpful and accurate answer:"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",   # or gpt-4o, gpt-3.5-turbo
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.3
    )

    return resp.choices[0].message.content.strip()



def generate_with_local(query, context_chunks):
    """Use Flan-T5 locally in hybrid mode."""
    ensure_local_model()
    context_text = "\n\n---\n\n".join(
        [f"Source: {c['source']}\nText: {c['text']}" for c in context_chunks]
    )
    prompt = f"""Answer the question below. Prefer the provided sources when possible, 
but you may also use your general knowledge if necessary. 
If you use the sources, mention which ones were useful.

SOURCES:
{context_text}

QUESTION: {query}

ANSWER:"""
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = model.generate(**inputs, max_new_tokens=256)
    return tok.decode(outputs[0], skip_special_tokens=True)


def answer_query(query, k=3):
    """Main RAG pipeline: retrieve → generate."""
    hits = retrieve(query, k=k)

    if GEN_BACKEND.upper() == "OPENAI":
        try:
            answer = generate_with_openai(query, hits)
        except Exception as e:
            print("OpenAI generation failed:", e)
            answer = generate_with_local(query, hits)
    else:
        answer = generate_with_local(query, hits)

    return {"answer": answer, "sources": [h["source"] for h in hits]}


if __name__ == "__main__":
    # Simple CLI for testing
    q = input("Ask: ")
    out = answer_query(q)
    print("\nANSWER:\n", out["answer"])
    print("SOURCES:", out["sources"])
