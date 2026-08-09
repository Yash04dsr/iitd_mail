"""
RAG-based knowledge base for OCS email triage.

Pipeline:
1. Structure-aware chunking of policy PDFs (section headers, tables, lists)
2. ChromaDB persistent vector store with metadata filtering
3. BM25 sparse index for hybrid retrieval
4. Reciprocal Rank Fusion (RRF)
5. Cross-encoder reranking (ONNX)
6. MMR diversity filtering

Features:
- Incremental index updates (only re-embeds changed documents)
- Disk-based embedding cache (avoids redundant Ollama calls)
- Automatic staleness detection
"""

from __future__ import annotations

import hashlib
import json
import pickle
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
CHROMA_DIR = BASE_DIR / "chroma_db"
BM25_PATH = BASE_DIR / "kb_bm25.pkl"
META_PATH = BASE_DIR / "kb_meta.json"
EMBED_CACHE_DIR = BASE_DIR / "cache" / "embeddings"

_SKIP_FILES = {
    "PhD Brochure.pdf",
    "2027 - PLACEMENT 2027 (UG).pdf",
}

EMBED_MODEL = "batiai/qwen3-embedding:0.6b"
COLLECTION_NAME = "ocs_knowledge_base"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "because", "but", "and", "or", "if", "while", "about", "up",
    "that", "this", "these", "those", "it", "its", "he", "she", "they",
    "we", "you", "i", "me", "my", "your", "his", "her", "their", "our",
    "what", "which", "who", "whom",
}

DEFAULT_ACRONYM_MAP = {
    "PPO": "PPO Pre Placement Offer",
    "PPI": "PPI Pre Placement Interview",
    "IBTO": "IBTO Industry Based Training Opportunity",
    "JNF": "JNF Job Notification Form",
    "INF": "INF Internship Notification Form",
    "CTC": "CTC Cost To Company",
    "PPT": "PPT Pre Placement Talk",
    "OCS": "OCS Office of Career Services",
    "AIPC": "AIPC All India Placement Committee",
    "IIT": "IIT Indian Institute of Technology",
}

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


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _get_ollama_host(config: dict | None = None) -> str:
    if config is None:
        config = _load_config()
    return config.get("ollama", {}).get("host", "http://localhost:11434")


def _get_acronym_map(config: dict | None = None) -> dict:
    if config is None:
        config = _load_config()
    retrieval_cfg = config.get("retrieval", {})
    return retrieval_cfg.get("acronym_map", DEFAULT_ACRONYM_MAP)


# ─── PDF Extraction ────────────────────────────────────────────────────────────

def _extract_pdf_text(path: Path) -> str:
    try:
        return extract_text(str(path)).strip()
    except Exception as e:
        print(f"  WARNING: Failed to parse PDF {path.name}: {e}")
        return ""


# ─── Structure-Aware Chunking ──────────────────────────────────────────────────

_HEADING_PATTERNS = [
    re.compile(r"^[A-Z][A-Z\s&:,/()-]{4,}$"),
    re.compile(r"^\d+\.[\d.]*\s+\S"),
    re.compile(r"^(?:Section|SECTION|Article|ARTICLE|Chapter|CHAPTER)\s+\w"),
    re.compile(r"^[IVXLC]+\.\s+\S"),
]


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 120:
        return False
    for pattern in _HEADING_PATTERNS:
        if pattern.match(line):
            return True
    return False


def _is_list_or_table(block: str) -> bool:
    lines = block.strip().splitlines()
    if len(lines) < 2:
        return False
    bullet_count = sum(1 for l in lines if re.match(r"^\s*[-•●▪◦*]\s", l) or re.match(r"^\s*\d+[.)]\s", l))
    if bullet_count >= len(lines) * 0.5:
        return True
    tab_count = sum(1 for l in lines if "\t" in l or re.search(r"\s{3,}", l))
    if tab_count >= len(lines) * 0.6:
        return True
    return False


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _chunk_document(text: str, source: str, max_tokens: int = 500, max_table_tokens: int = 800) -> list[dict]:
    """Split document into chunks respecting structure."""
    if "Timeline" in source and "OCS" in source:
        return [{"text": _TIMELINE_OVERRIDE, "source": source, "section": "Timeline", "chunk_type": "list"}]

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'-- \d+ of \d+ --', '', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = text.strip()

    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = source
    current_lines: list[str] = []

    for line in lines:
        if _is_heading(line):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks = []
    for heading, sec_lines in sections:
        sec_text = "\n".join(sec_lines).strip()
        if not sec_text or len(sec_text) < 30:
            continue

        paragraphs = re.split(r'\n\n+', sec_text)
        current_block = ""
        current_type = "prose"

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_is_list = _is_list_or_table(para)
            para_tokens = _estimate_tokens(para)
            limit = max_table_tokens if para_is_list else max_tokens

            if para_is_list and para_tokens <= max_table_tokens:
                if current_block:
                    chunks.append({
                        "text": f"[{heading}]\n{current_block.strip()}",
                        "source": source,
                        "section": heading,
                        "chunk_type": current_type,
                    })
                    current_block = ""
                chunks.append({
                    "text": f"[{heading}]\n{para}",
                    "source": source,
                    "section": heading,
                    "chunk_type": "list" if "\t" not in para else "table",
                })
                continue

            combined_tokens = _estimate_tokens(current_block + "\n\n" + para)
            if combined_tokens <= max_tokens:
                current_block = f"{current_block}\n\n{para}" if current_block else para
                if para_is_list:
                    current_type = "list"
            else:
                if current_block:
                    chunks.append({
                        "text": f"[{heading}]\n{current_block.strip()}",
                        "source": source,
                        "section": heading,
                        "chunk_type": current_type,
                    })
                if para_tokens > max_tokens:
                    words = para.split()
                    current_block = ""
                    for w in words:
                        test = f"{current_block} {w}" if current_block else w
                        if _estimate_tokens(test) > max_tokens:
                            if current_block:
                                chunks.append({
                                    "text": f"[{heading}]\n{current_block.strip()}",
                                    "source": source,
                                    "section": heading,
                                    "chunk_type": "prose",
                                })
                            current_block = w
                        else:
                            current_block = test
                else:
                    current_block = para
                current_type = "list" if para_is_list else "prose"

        if current_block.strip():
            chunks.append({
                "text": f"[{heading}]\n{current_block.strip()}",
                "source": source,
                "section": heading,
                "chunk_type": current_type,
            })

    return chunks


# ─── BM25 Preprocessing ───────────────────────────────────────────────────────

def _tokenize_for_bm25(text: str, acronym_map: dict | None = None) -> list[str]:
    """Tokenize text for BM25 with stopword removal and acronym expansion."""
    if acronym_map is None:
        acronym_map = DEFAULT_ACRONYM_MAP

    text_expanded = text
    for acronym, expansion in acronym_map.items():
        text_expanded = re.sub(
            rf'\b{re.escape(acronym)}\b',
            expansion,
            text_expanded,
            flags=re.IGNORECASE,
        )

    text_lower = text_expanded.lower()
    tokens = re.findall(r'[a-z0-9]+(?:[-_][a-z0-9]+)*', text_lower)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


# ─── Embedding with Cache ──────────────────────────────────────────────────────

def _embedding_cache_key(text: str, model: str = EMBED_MODEL) -> str:
    """Generate a cache key for an embedding."""
    content = f"{model}:{text}"
    return hashlib.sha256(content.encode()).hexdigest()


def _get_or_embed(text: str, host: str, model: str = EMBED_MODEL) -> list[float]:
    """Embed text with disk cache. Returns embedding as list of floats."""
    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = _embedding_cache_key(text, model)
    cache_path = EMBED_CACHE_DIR / f"{cache_key}.npy"

    if cache_path.exists():
        return np.load(cache_path).tolist()

    resp = requests.post(
        f"{host}/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    embedding = resp.json()["embedding"]

    np.save(cache_path, np.array(embedding, dtype=np.float32))
    return embedding


def _embed_batch(texts: list[str], host: str, model: str = EMBED_MODEL) -> list[list[float]]:
    """Embed a list of texts using cached embeddings."""
    embeddings = []
    for text in texts:
        try:
            emb = _get_or_embed(text, host, model)
            embeddings.append(emb)
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {host}. Make sure Ollama is running: `ollama serve`"
            )
        except Exception as e:
            print(f"  WARNING: Embedding failed for chunk, using zeros: {e}")
            if embeddings:
                embeddings.append([0.0] * len(embeddings[0]))
            else:
                raise
    return embeddings


def _embed_single(text: str, host: str, model: str = EMBED_MODEL) -> np.ndarray:
    """Embed a single text for query time. Returns 1D numpy array."""
    emb = _get_or_embed(text, host, model)
    return np.array(emb, dtype=np.float32)


# ─── ChromaDB Management ──────────────────────────────────────────────────────

def _get_chroma_client():
    """Get or create a persistent ChromaDB client."""
    import chromadb
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_collection():
    """Get the OCS knowledge base collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ─── Index Building (Incremental) ─────────────────────────────────────────────

def _compute_file_hash(path: Path) -> str:
    """Compute SHA256 of a file's content for change detection."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _load_file_hashes() -> dict[str, str]:
    """Load stored file content hashes from metadata."""
    if not META_PATH.exists():
        return {}
    try:
        meta = json.loads(META_PATH.read_text())
        return meta.get("file_hashes", {})
    except (json.JSONDecodeError, OSError):
        return {}


def _save_meta(file_hashes: dict[str, str], num_chunks: int):
    """Save metadata including file hashes."""
    meta = {
        "file_hashes": file_hashes,
        "num_chunks": num_chunks,
        "embed_model": EMBED_MODEL,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))


def build_index(config: dict | None = None, force: bool = False) -> int:
    """
    Incrementally build/update the knowledge base index.

    Only re-processes files that have changed since last build.
    Returns total chunk count.
    """
    if config is None:
        config = _load_config()

    knowledge_dir = BASE_DIR / config.get("knowledge_dir", "DOC_FOR REFERENCE")
    host = _get_ollama_host(config)
    acronym_map = _get_acronym_map(config)
    retrieval_cfg = config.get("retrieval", {})
    max_tokens = retrieval_cfg.get("chunk_max_tokens", 500)
    max_table_tokens = retrieval_cfg.get("chunk_max_table_tokens", 800)

    collection = _get_collection()
    stored_hashes = _load_file_hashes()
    current_hashes: dict[str, str] = {}

    current_files = set()
    for fpath in sorted(knowledge_dir.iterdir()):
        if fpath.name in _SKIP_FILES:
            continue
        if fpath.suffix.lower() in (".pdf", ".md"):
            current_files.add(fpath.name)
            current_hashes[fpath.name] = _compute_file_hash(fpath)

    # Determine which files changed
    if force:
        changed_files = current_files
        removed_files = set()
    else:
        changed_files = {
            f for f in current_files
            if current_hashes.get(f) != stored_hashes.get(f)
        }
        removed_files = set(stored_hashes.keys()) - current_files

    if not changed_files and not removed_files:
        existing = collection.count()
        print(f"Index is up-to-date ({existing} chunks). Use force=True to rebuild.")
        return existing

    # Remove stale chunks from ChromaDB
    for removed_file in removed_files:
        source_name = Path(removed_file).stem
        try:
            existing_ids = collection.get(where={"source": source_name})["ids"]
            if existing_ids:
                collection.delete(ids=existing_ids)
                print(f"  Removed {len(existing_ids)} chunks from deleted file: {removed_file}")
        except Exception:
            pass

    # Process changed files
    all_new_chunks = []
    for fname in sorted(changed_files):
        fpath = knowledge_dir / fname
        source_name = fpath.stem

        # Delete old chunks for this file
        try:
            existing_ids = collection.get(where={"source": source_name})["ids"]
            if existing_ids:
                collection.delete(ids=existing_ids)
        except Exception:
            pass

        # Extract and chunk
        if fpath.suffix.lower() == ".pdf":
            content = _extract_pdf_text(fpath)
        else:
            content = fpath.read_text(encoding="utf-8", errors="replace").strip()

        if not content or len(content) < 50:
            print(f"  SKIP {fname}: too short or empty")
            continue

        chunks = _chunk_document(content, source=source_name, max_tokens=max_tokens, max_table_tokens=max_table_tokens)
        all_new_chunks.extend(chunks)
        print(f"  {fname}: {len(chunks)} chunks")

    if all_new_chunks:
        print(f"\nEmbedding {len(all_new_chunks)} new/changed chunks...")
        start = time.time()
        texts = [c["text"] for c in all_new_chunks]
        embeddings = _embed_batch(texts, host)
        elapsed = time.time() - start
        print(f"  Embedded in {elapsed:.1f}s")

        # Upsert into ChromaDB
        ids = []
        documents = []
        metadatas = []
        embs = []

        # Assign per-source chunk indices for Small-to-Big neighbor expansion
        source_counters: dict[str, int] = {}
        for i, chunk in enumerate(all_new_chunks):
            src = chunk["source"]
            idx_in_source = source_counters.get(src, 0)
            source_counters[src] = idx_in_source + 1

            chunk_id = hashlib.md5(f"{src}:{chunk['section']}:{idx_in_source}:{chunk['text'][:100]}".encode()).hexdigest()
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append({
                "source": src,
                "section": chunk.get("section", ""),
                "chunk_type": chunk.get("chunk_type", "prose"),
                "chunk_index": idx_in_source,
            })
            embs.append(embeddings[i])

        # ChromaDB has a batch limit, upsert in chunks of 500
        batch_size = 500
        for batch_start in range(0, len(ids), batch_size):
            batch_end = batch_start + batch_size
            collection.upsert(
                ids=ids[batch_start:batch_end],
                documents=documents[batch_start:batch_end],
                metadatas=metadatas[batch_start:batch_end],
                embeddings=embs[batch_start:batch_end],
            )

    # Rebuild BM25 index from all chunks in collection
    print("Rebuilding BM25 index...")
    all_data = collection.get(include=["documents", "metadatas"])
    all_texts = all_data["documents"]
    all_metas = all_data["metadatas"]

    from rank_bm25 import BM25Okapi
    tokenized_corpus = [_tokenize_for_bm25(t, acronym_map) for t in all_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "texts": all_texts, "metadatas": all_metas}, f)
    print(f"  BM25 index saved ({len(all_texts)} chunks).")

    total = collection.count()
    _save_meta(current_hashes, total)
    print(f"\nIndex updated. Total chunks in ChromaDB: {total}")
    return total


def load_index():
    """Load BM25 data from disk. ChromaDB is accessed directly."""
    with open(BM25_PATH, "rb") as f:
        return pickle.load(f)


# ─── Hybrid Retrieval ──────────────────────────────────────────────────────────

def _rrf_fuse(rankings: list[list], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Each ranking is a list of (id, ...) tuples or just ids."""
    scores: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            doc_id = item if isinstance(item, str) else item[0]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs


def _vector_search(query_embedding: list[float], collection, top_n: int = 20) -> list[str]:
    """Query ChromaDB for top-N similar documents. Returns list of IDs."""
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_n, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return results["ids"][0] if results["ids"] else []


def _bm25_search(query: str, bm25_data: dict, acronym_map: dict, top_n: int = 20) -> list[str]:
    """Return top-N document texts from BM25. Returns indices as strings for RRF compatibility."""
    bm25 = bm25_data["bm25"]
    tokens = _tokenize_for_bm25(query, acronym_map)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[-top_n:][::-1]
    return [str(int(i)) for i in top_indices if scores[i] > 0]


# ─── Reranking ─────────────────────────────────────────────────────────────────

def _rerank_with_cross_encoder(
    query: str,
    passages: list[str],
    top_k: int = 6,
) -> list[tuple[int, float]]:
    """Rerank passages using ONNX cross-encoder."""
    try:
        from reranker import rerank_passages
        scores = rerank_passages(query, passages)
        scored = list(enumerate(scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    except ImportError:
        print("  WARNING: reranker module not available, using RRF scores only")
        return [(i, 1.0 / (i + 1)) for i in range(min(top_k, len(passages)))]
    except Exception as e:
        print(f"  WARNING: Reranking failed ({e}), using RRF scores only")
        return [(i, 1.0 / (i + 1)) for i in range(min(top_k, len(passages)))]


# ─── MMR Diversity ─────────────────────────────────────────────────────────────

def _mmr_filter(
    candidates: list[dict],
    max_per_source: int = 3,
    similarity_threshold: float = 0.85,
    final_k: int = 6,
) -> list[dict]:
    """Apply source diversity filtering. Candidates are dicts with text/source/score."""
    selected = []
    source_counts: dict[str, int] = {}

    for cand in candidates:
        if len(selected) >= final_k:
            break

        source = cand.get("source", "")
        if source and source_counts.get(source, 0) >= max_per_source:
            continue

        selected.append(cand)
        source_counts[source] = source_counts.get(source, 0) + 1

    return selected


# ─── Small-to-Big Context Expansion ───────────────────────────────────────────

def _expand_with_neighbors(
    results: list[dict],
    collection,
    bm25_data: dict,
    window: int = 1,
) -> list[dict]:
    """
    Expand each retrieved chunk with ±window neighboring chunks from the same source.
    Merges overlapping expansions and preserves original ordering.
    """
    expanded = []
    seen_keys: set[str] = set()

    for result in results:
        source = result.get("source", "")
        chunk_idx = result.get("chunk_index")

        if chunk_idx is None or not source:
            expanded.append(result)
            key = f"{source}:{result['text'][:50]}"
            seen_keys.add(key)
            continue

        # Fetch neighbors from ChromaDB by source + chunk_index range
        neighbor_indices = list(range(
            max(0, chunk_idx - window),
            chunk_idx + window + 1
        ))

        neighbor_texts = []
        for ni in neighbor_indices:
            key = f"{source}:{ni}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            if ni == chunk_idx:
                neighbor_texts.append((ni, result["text"]))
                continue

            # Try ChromaDB first
            try:
                hits = collection.get(
                    where={"$and": [{"source": source}, {"chunk_index": ni}]},
                    include=["documents"],
                )
                if hits["documents"]:
                    neighbor_texts.append((ni, hits["documents"][0]))
                    continue
            except Exception:
                pass

            # Fallback: search BM25 data
            for idx, meta in enumerate(bm25_data.get("metadatas", [])):
                if meta.get("source") == source and meta.get("chunk_index") == ni:
                    neighbor_texts.append((ni, bm25_data["texts"][idx]))
                    break

        # Sort by chunk_index and merge into one expanded text
        neighbor_texts.sort(key=lambda x: x[0])
        if len(neighbor_texts) > 1:
            merged_text = "\n\n".join(t for _, t in neighbor_texts)
            expanded_result = result.copy()
            expanded_result["text"] = merged_text
            expanded_result["expanded"] = True
            expanded.append(expanded_result)
        else:
            expanded.append(result)

    return expanded


# ─── Query Expansion ───────────────────────────────────────────────────────────

def _expand_query(query: str, config: dict) -> list[str]:
    """Extract search keywords from query using LLM for better recall."""
    ollama_cfg = config.get("ollama", {})
    model = ollama_cfg.get("model", "qwen3:8b")
    host = ollama_cfg.get("host", "http://localhost:11434")

    prompt = (
        "Extract 3-5 search keywords from this email query for finding relevant "
        "OCS (Office of Career Services) policy documents. "
        "Reply with ONLY comma-separated keywords, nothing else.\n\n"
        f"Query: {query[:500]}"
    )

    try:
        resp = requests.post(
            f"{host}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 50},
            },
            timeout=30,
        )
        resp.raise_for_status()
        keywords = resp.json().get("response", "").strip()
        keywords = re.sub(r"[<>/*]", "", keywords)
        return [kw.strip() for kw in keywords.split(",") if kw.strip()]
    except Exception:
        return []


# ─── Main Retrieve Function ───────────────────────────────────────────────────

_INDEX_CACHE: dict = {}


def retrieve(
    query: str,
    top_k: int | None = None,
    config: dict | None = None,
    use_reranker: bool = True,
    use_query_expansion: bool = True,
) -> list[dict]:
    """
    Hybrid retrieval pipeline:
    1. (Optional) Query expansion via LLM
    2. BM25 search (top-N)
    3. ChromaDB vector search (top-N)
    4. RRF fusion
    5. Cross-encoder reranking
    6. MMR diversity filtering
    """
    if config is None:
        config = _load_config()

    retrieval_cfg = config.get("retrieval", {})
    if top_k is None:
        top_k = retrieval_cfg.get("default_top_k", 10)
    rrf_k = retrieval_cfg.get("rrf_k", 60)
    fusion_top_n = retrieval_cfg.get("fusion_top_n", 20)
    rerank_candidates = retrieval_cfg.get("rerank_candidates", 20)
    max_per_source = retrieval_cfg.get("max_per_source", 3)
    mmr_threshold = retrieval_cfg.get("mmr_similarity_threshold", 0.85)

    # Load BM25 (cached)
    if "bm25_data" not in _INDEX_CACHE:
        if not BM25_PATH.exists():
            print("Index not found. Building...")
            build_index(config)
        _INDEX_CACHE["bm25_data"] = load_index()

    bm25_data = _INDEX_CACHE["bm25_data"]
    collection = _get_collection()
    acronym_map = _get_acronym_map(config)
    host = _get_ollama_host(config)

    # Query expansion
    queries = [query]
    if use_query_expansion:
        keywords = _expand_query(query, config)
        if keywords:
            queries.append(" ".join(keywords))

    # Collect rankings from all queries
    all_vector_rankings = []
    all_bm25_rankings = []

    for q in queries:
        try:
            query_emb = _get_or_embed(q, host)
            vec_ids = _vector_search(query_emb, collection, top_n=fusion_top_n)
            all_vector_rankings.append(vec_ids)
        except Exception as e:
            print(f"  WARNING: Vector search failed for query ({e}), using BM25 only")

        bm25_ids = _bm25_search(q, bm25_data, acronym_map, top_n=fusion_top_n)
        if bm25_ids:
            all_bm25_rankings.append(bm25_ids)

    # RRF fusion
    all_rankings = all_vector_rankings + all_bm25_rankings
    if not all_rankings:
        return []

    fused = _rrf_fuse(all_rankings, k=rrf_k)
    candidate_ids = [doc_id for doc_id, _ in fused[:rerank_candidates]]

    # Fetch candidate texts from ChromaDB and BM25 data
    candidates = []
    for cid in candidate_ids:
        if cid.isdigit():
            idx = int(cid)
            if idx < len(bm25_data["texts"]):
                candidates.append({
                    "text": bm25_data["texts"][idx],
                    "source": bm25_data["metadatas"][idx].get("source", ""),
                    "section": bm25_data["metadatas"][idx].get("section", ""),
                    "chunk_type": bm25_data["metadatas"][idx].get("chunk_type", "prose"),
                    "chunk_index": bm25_data["metadatas"][idx].get("chunk_index"),
                    "id": cid,
                })
        else:
            try:
                result = collection.get(ids=[cid], include=["documents", "metadatas"])
                if result["documents"]:
                    candidates.append({
                        "text": result["documents"][0],
                        "source": result["metadatas"][0].get("source", ""),
                        "section": result["metadatas"][0].get("section", ""),
                        "chunk_type": result["metadatas"][0].get("chunk_type", "prose"),
                        "chunk_index": result["metadatas"][0].get("chunk_index"),
                        "id": cid,
                    })
            except Exception:
                pass

    if not candidates:
        return []

    # Reranking
    if use_reranker and len(candidates) > top_k:
        passages = [c["text"] for c in candidates]
        reranked = _rerank_with_cross_encoder(query, passages, top_k=top_k + 4)
        reranked_candidates = []
        for idx, score in reranked:
            cand = candidates[idx].copy()
            cand["score"] = score
            reranked_candidates.append(cand)
        candidates = reranked_candidates
    else:
        for i, cand in enumerate(candidates):
            cand["score"] = 1.0 / (i + 1)

    # MMR diversity filtering
    final = _mmr_filter(
        candidates,
        max_per_source=max_per_source,
        similarity_threshold=mmr_threshold,
        final_k=top_k,
    )

    # Small-to-Big: expand each result with ±1 neighboring chunks
    final = _expand_with_neighbors(final, collection, bm25_data, window=1)

    results = []
    for cand in final:
        results.append({
            "text": cand["text"],
            "source": cand["source"],
            "section": cand.get("section", ""),
            "chunk_type": cand.get("chunk_type", "prose"),
            "score": float(cand.get("score", 0.0)),
            "expanded": cand.get("expanded", False),
        })

    return results


# ─── Health Check ──────────────────────────────────────────────────────────────

def health_check(config: dict | None = None) -> dict:
    """Verify all RAG components are operational."""
    if config is None:
        config = _load_config()

    status = {
        "ollama_reachable": False,
        "embedding_model_available": False,
        "chromadb_collection_exists": False,
        "chromadb_chunk_count": 0,
        "bm25_exists": False,
        "reranker_available": False,
        "knowledge_dir_exists": False,
        "pdf_count": 0,
    }

    host = _get_ollama_host(config)

    try:
        resp = requests.get(f"{host}/api/tags", timeout=5)
        resp.raise_for_status()
        status["ollama_reachable"] = True
        models = [m["name"] for m in resp.json().get("models", [])]
        status["embedding_model_available"] = any(EMBED_MODEL.split(":")[0] in m for m in models)
    except Exception:
        pass

    try:
        collection = _get_collection()
        count = collection.count()
        status["chromadb_collection_exists"] = count > 0
        status["chromadb_chunk_count"] = count
    except Exception:
        pass

    status["bm25_exists"] = BM25_PATH.exists()

    knowledge_dir = BASE_DIR / config.get("knowledge_dir", "DOC_FOR REFERENCE")
    status["knowledge_dir_exists"] = knowledge_dir.exists()
    if knowledge_dir.exists():
        status["pdf_count"] = len([f for f in knowledge_dir.iterdir() if f.suffix.lower() == ".pdf"])

    try:
        from reranker import health_check as reranker_health
        status["reranker_available"] = reranker_health()
    except ImportError:
        status["reranker_available"] = False
    except Exception:
        status["reranker_available"] = False

    return status


# ─── LangChain BaseRetriever Adapter ──────────────────────────────────────────

try:
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.documents import Document
    from typing import Any

    class OCSHybridRetriever(BaseRetriever):
        """
        LangChain-compatible retriever wrapping the full hybrid pipeline:
        BM25 + ChromaDB vector search -> RRF fusion -> ONNX cross-encoder rerank
        -> MMR diversity filter -> Small-to-Big context expansion.

        This is a thin adapter — all retrieval logic is in the retrieve() function above.
        """

        config: dict = {}
        top_k: int = 6
        use_reranker: bool = True
        use_query_expansion: bool = True

        class Config:
            arbitrary_types_allowed = True

        def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
            results = retrieve(
                query,
                top_k=self.top_k,
                config=self.config if self.config else _load_config(),
                use_reranker=self.use_reranker,
                use_query_expansion=self.use_query_expansion,
            )
            return [
                Document(
                    page_content=r["text"],
                    metadata={
                        "source": r["source"],
                        "section": r.get("section", ""),
                        "chunk_type": r.get("chunk_type", "prose"),
                        "score": r.get("score", 0.0),
                        "expanded": r.get("expanded", False),
                    },
                )
                for r in results
            ]

except ImportError:
    pass


# ─── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    config = _load_config()

    if "--health-check" in sys.argv:
        print("RAG Pipeline Health Check")
        print("=" * 40)
        status = health_check(config)
        for key, value in status.items():
            if isinstance(value, bool):
                icon = "OK" if value else "FAIL"
            elif isinstance(value, int):
                icon = str(value) if value > 0 else "FAIL"
            else:
                icon = str(value)
            print(f"  {key}: {icon}")
        critical = status["ollama_reachable"] and status["chromadb_collection_exists"] and status["bm25_exists"]
        sys.exit(0 if critical else 1)

    if "--rebuild" in sys.argv:
        print("Rebuilding knowledge base index...\n")
        build_index(config, force=True)
    else:
        build_index(config, force=False)

    query = " ".join(sys.argv[1:]).replace("--rebuild", "").replace("--health-check", "").strip()
    if not query:
        query = "What is the tentative timeline for internship and placement interviews?"

    print(f"\nQuery: {query}\n")
    results = retrieve(query, top_k=6, config=config)

    for i, r in enumerate(results):
        print(f"--- Result {i+1} (score: {r['score']:.4f}, source: {r['source']}, section: {r['section']}) ---")
        print(r["text"][:400])
        print()
