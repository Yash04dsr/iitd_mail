"""
RAG-based knowledge base for OCS email triage.

Chunks policy PDFs, embeds them via Ollama (nomic-embed-text),
stores vectors as a numpy .npz file for fast cosine-similarity retrieval.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import yaml
from pdfminer.high_level import extract_text

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
INDEX_PATH = BASE_DIR / "kb_index.npz"
CHUNKS_PATH = BASE_DIR / "kb_chunks.json"

_SKIP_FILES = {
    "OCS Brochure 2025-26 (9 October 2025).pdf",
    "PhD Brochure.pdf",
}

EMBED_MODEL = "nomic-embed-text"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _get_ollama_host(config: dict | None = None) -> str:
    if config is None:
        config = _load_config()
    return config.get("ollama", {}).get("host", "http://localhost:11434")


def _extract_pdf_text(path: Path) -> str:
    try:
        return extract_text(str(path)).strip()
    except Exception:
        return ""


_TIMELINE_OVERRIDE = """OCS Timeline 2026-27 (Tentative):
- Company Registrations: OPEN (started 18th June 2026). Recruiters can register now on the OCS portal.
- Internship Pre-Processes Start: Mid-July 2026
- Internship Offline Pre-Processes Start: 19th July 2026
- Internship Interviews Start: 1st August 2026
- Placement Pre-Processes Start: Mid-September 2026
- Student Blackout Period: 8th – 26th November 2026
- Placement Interviews (Phase 1): 1st – 20th December 2026
- Internship/Placement Processes Continue: Mid-January 2027 onwards
Contact: placement@iitd.ac.in | internship_ocs@iitd.ac.in | phd_placement@iitd.ac.in"""


def _chunk_text(text: str, source: str, chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    """Split text into overlapping chunks, trying to break at paragraph/section boundaries."""
    if "Timeline" in source and "OCS" in source:
        return [{"text": _TIMELINE_OVERRIDE, "source": source}]

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'-- \d+ of \d+ --', '', text)
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    text = text.strip()

    paragraphs = re.split(r'\n\n+', text)

    chunks = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append({"text": current.strip(), "source": source})
            if len(para) > chunk_size:
                words = para.split()
                current = ""
                for w in words:
                    if len(current) + len(w) + 1 > chunk_size:
                        chunks.append({"text": current.strip(), "source": source})
                        start = max(0, len(current.split()) - overlap // 5)
                        current = " ".join(current.split()[start:]) + " " + w
                    else:
                        current = f"{current} {w}" if current else w
            else:
                current = para

    if current.strip():
        chunks.append({"text": current.strip(), "source": source})

    return chunks


def _embed_batch(texts: list[str], host: str) -> np.ndarray:
    """Embed a list of texts using Ollama's embedding API."""
    embeddings = []
    for text in texts:
        resp = requests.post(
            f"{host}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        emb = resp.json()["embedding"]
        embeddings.append(emb)
    return np.array(embeddings, dtype=np.float32)


def build_index(config: dict | None = None, force: bool = False) -> tuple[list[dict], np.ndarray]:
    """Extract text from all PDFs, chunk, embed, and save the index."""
    if config is None:
        config = _load_config()

    if not force and INDEX_PATH.exists() and CHUNKS_PATH.exists():
        print("Index already exists. Use force=True to rebuild.")
        return load_index()

    knowledge_dir = BASE_DIR / config.get("knowledge_dir", "DOC_FOR REFERENCE")
    host = _get_ollama_host(config)

    all_chunks = []
    for fpath in sorted(knowledge_dir.iterdir()):
        if fpath.name in _SKIP_FILES:
            continue

        if fpath.suffix.lower() == ".pdf":
            content = _extract_pdf_text(fpath)
        elif fpath.suffix.lower() == ".md":
            content = fpath.read_text(encoding="utf-8", errors="replace").strip()
        else:
            continue

        if not content or len(content) < 50:
            continue

        chunks = _chunk_text(content, source=fpath.stem)
        all_chunks.extend(chunks)
        print(f"  {fpath.name}: {len(chunks)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Embedding chunks (this may take a minute)...")

    start = time.time()
    texts = [c["text"] for c in all_chunks]
    embeddings = _embed_batch(texts, host)
    elapsed = time.time() - start
    print(f"Embedded {len(all_chunks)} chunks in {elapsed:.1f}s")

    np.savez_compressed(INDEX_PATH, embeddings=embeddings)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Saved index to {INDEX_PATH.name} and {CHUNKS_PATH.name}")
    return all_chunks, embeddings


def load_index() -> tuple[list[dict], np.ndarray]:
    """Load the pre-built index from disk."""
    with open(CHUNKS_PATH, "r") as f:
        chunks = json.load(f)
    data = np.load(INDEX_PATH)
    embeddings = data["embeddings"]
    return chunks, embeddings


def retrieve(
    query: str,
    top_k: int = 5,
    config: dict | None = None,
    _cache: dict = {},
) -> list[dict]:
    """Retrieve the top-k most relevant chunks for a query."""
    if "chunks" not in _cache:
        if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
            build_index(config)
        _cache["chunks"], _cache["embeddings"] = load_index()

    chunks = _cache["chunks"]
    embeddings = _cache["embeddings"]

    if config is None:
        config = _load_config()
    host = _get_ollama_host(config)

    resp = requests.post(
        f"{host}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": query},
        timeout=30,
    )
    resp.raise_for_status()
    query_emb = np.array(resp.json()["embedding"], dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb)
    norms = np.maximum(norms, 1e-10)
    similarities = embeddings @ query_emb / norms

    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "score": float(similarities[idx]),
        })

    return results


if __name__ == "__main__":
    import sys

    config = _load_config()

    if "--rebuild" in sys.argv or not INDEX_PATH.exists():
        print("Building knowledge base index...\n")
        build_index(config, force=True)
    else:
        print("Index exists. Use --rebuild to force rebuild.\n")

    query = " ".join(sys.argv[1:]).replace("--rebuild", "").strip()
    if not query:
        query = "What is the tentative timeline for internship and placement interviews?"

    print(f"\nQuery: {query}\n")
    results = retrieve(query, top_k=5, config=config)

    for i, r in enumerate(results):
        print(f"--- Result {i+1} (score: {r['score']:.3f}, source: {r['source']}) ---")
        print(r["text"][:300])
        print()
