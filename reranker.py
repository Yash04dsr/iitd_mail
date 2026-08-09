"""
ONNX-based cross-encoder reranker for passage relevance scoring.

Uses BAAI/bge-reranker-base via ONNX Runtime — the only BGE reranker with
a native ONNX export. Avoids a ~2GB PyTorch dependency.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models" / "reranker"

_MODEL_ID = "BAAI/bge-reranker-base"
_ONNX_FILENAME = "model.onnx"

_session = None
_tokenizer = None


def _ensure_model_downloaded() -> Path:
    """Download the ONNX reranker model if not present."""
    model_path = MODELS_DIR / _ONNX_FILENAME
    tokenizer_path = MODELS_DIR / "tokenizer.json"

    if model_path.exists() and tokenizer_path.exists():
        return MODELS_DIR

    print(f"Downloading reranker model ({_MODEL_ID})...")
    print("This is a one-time download (~570MB)...")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(
            repo_id=_MODEL_ID,
            filename="onnx/model.onnx",
            local_dir=MODELS_DIR,
            local_dir_use_symlinks=False,
        )
        downloaded_onnx = MODELS_DIR / "onnx" / "model.onnx"
        if downloaded_onnx.exists() and not model_path.exists():
            downloaded_onnx.rename(model_path)

        for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            try:
                hf_hub_download(
                    repo_id=_MODEL_ID,
                    filename=fname,
                    local_dir=MODELS_DIR,
                    local_dir_use_symlinks=False,
                )
            except Exception:
                pass

        if not model_path.exists():
            onnx_candidates = list(MODELS_DIR.rglob("*.onnx"))
            if onnx_candidates:
                onnx_candidates[0].rename(model_path)

    except Exception as e:
        raise RuntimeError(
            f"Failed to download reranker model ({_MODEL_ID}). Error: {e}\n"
            "Install manually: pip install huggingface-hub && "
            f"huggingface-cli download {_MODEL_ID} onnx/model.onnx --local-dir models/reranker/"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Reranker ONNX model not found at {model_path}. "
            "Please download manually or check your internet connection."
        )

    print(f"  Reranker model saved to {MODELS_DIR}")
    return MODELS_DIR


def _load_model():
    """Load ONNX model and tokenizer into memory."""
    global _session, _tokenizer

    if _session is not None and _tokenizer is not None:
        return

    model_dir = _ensure_model_downloaded()
    model_path = model_dir / _ONNX_FILENAME

    import onnxruntime as ort
    from tokenizers import Tokenizer

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = os.cpu_count() or 4

    _session = ort.InferenceSession(str(model_path), sess_options, providers=["CPUExecutionProvider"])

    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        tokenizer_candidates = list(model_dir.rglob("tokenizer.json"))
        if tokenizer_candidates:
            tokenizer_path = tokenizer_candidates[0]
        else:
            raise FileNotFoundError(
                f"tokenizer.json not found in {model_dir}. "
                "Please download the tokenizer files."
            )

    _tokenizer = Tokenizer.from_file(str(tokenizer_path))
    _tokenizer.enable_truncation(max_length=512)
    _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=None)


def rerank_passages(query: str, passages: list[str], batch_size: int = 12) -> list[float]:
    """
    Score query-passage pairs using the cross-encoder.

    Args:
        query: The search query
        passages: List of passage texts to score
        batch_size: Batch size for inference

    Returns:
        List of relevance scores (higher = more relevant)
    """
    _load_model()

    pairs = [[query, passage] for passage in passages]

    encodings = _tokenizer.encode_batch(
        [f"{q} [SEP] {p}" for q, p in pairs]
    )

    input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

    input_names = [inp.name for inp in _session.get_inputs()]
    feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = token_type_ids

    outputs = _session.run(None, feeds)

    logits = outputs[0]
    if logits.ndim == 2:
        scores = logits[:, 0].tolist()
    else:
        scores = logits.flatten().tolist()

    return scores


def health_check() -> bool:
    """Check if the reranker model is available and loadable."""
    try:
        model_path = MODELS_DIR / _ONNX_FILENAME
        tokenizer_path = MODELS_DIR / "tokenizer.json"
        if not model_path.exists() or not tokenizer_path.exists():
            return False
        _load_model()
        return True
    except Exception:
        return False


if __name__ == "__main__":
    print("Testing reranker...")
    _load_model()

    query = "What is the internship policy?"
    passages = [
        "The internship duration must be at least 8 weeks for BTech students.",
        "IIT Delhi campus is located in Hauz Khas, New Delhi.",
        "Recruiters must register on the OCS portal before conducting interviews.",
    ]

    scores = rerank_passages(query, passages)
    print(f"\nQuery: {query}\n")
    for passage, score in sorted(zip(passages, scores), key=lambda x: x[1], reverse=True):
        print(f"  Score: {score:.4f} | {passage[:80]}")
