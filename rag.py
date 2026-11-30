import time
import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from google import genai

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.8-flash"
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def load_pdf(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    return [(i + 1, page.get_text()) for i, page in enumerate(doc)]


def chunk_pages(pages, chunk_words=250, overlap=50):
    chunks = []
    step = chunk_words - overlap
    for page_no, text in pages:
        words = text.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + chunk_words])
            chunks.append({"text": piece, "page": page_no})
            if start + chunk_words >= len(words):
                break
    return chunks


def build_index(chunks):
    texts = [c["text"] for c in chunks]
    emb = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    emb = np.array(emb, dtype="float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def retrieve(question, index, chunks, k=4):
    q = get_embedder().encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.array(q, dtype="float32"), min(k, len(chunks)))
    return [
        {**chunks[i], "score": float(s)}
        for s, i in zip(scores[0], ids[0])
        if i != -1
    ]


def answer(question, hits, api_key, min_score=0.25):
    if not hits or hits[0]["score"] < min_score:
        return "I couldn't find this in your notes."

    context = "\n\n".join(f"[Page {h['page']}]\n{h['text']}" for h in hits)
    prompt = f"""You are a study assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I couldn't find this in your notes."
Explain clearly and simply, and mention page numbers like (Page 5).

Context:
{context}

Question: {question}

Answer:"""

        client = genai.Client(api_key=api_key)
    for attempt in range(4):
        try:
            resp = client.models.generate_content(model=LLM_MODEL, contents=prompt)
            return resp.text
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(2 ** attempt)
                continue
            raise
    return "The AI model is busy right now. Please try again in a minute."
