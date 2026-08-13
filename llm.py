"""
Shared LLM instances for the OCS Email Triage system.

Provides centralized ChatOllama configuration with retry logic,
eliminating duplicated requests.post() patterns across modules.
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import yaml
from langchain_ollama import ChatOllama

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"

# Keep models resident in RAM for 30 minutes after last use.
# This preserves the KV cache (prompt prefix reuse) across email batches.
# Default Ollama value is "5m" which would evict the cache between runs.
_KEEP_ALIVE = "30m"


@lru_cache(maxsize=1)
def _load_ollama_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    return config.get("ollama", {})


def get_llm(temperature: float = 0.1, num_predict: int = 2048) -> ChatOllama:
    """Get a ChatOllama instance for structured tasks (classification fallback, etc.).
    Uses the primary model (qwen3:8b). num_predict=2048 accounts for thinking tokens.
    keep_alive=30m preserves the KV cache across sequential requests.
    """
    cfg = _load_ollama_config()
    return ChatOllama(
        model=cfg.get("model", "qwen3:8b"),
        base_url=cfg.get("host", "http://localhost:11434"),
        temperature=temperature,
        num_predict=num_predict,
        keep_alive=_KEEP_ALIVE,
    )


def get_llm_fast(temperature: float = 0.1, num_predict: int = 2048) -> ChatOllama:
    """Get a fast ChatOllama instance using qwen3:1.7b for classification tasks.
    ~4.7x faster than the 8b model, ~90% accuracy on categorical tasks.
    Use with hybrid fallback: if confidence is low, retry with get_llm().
    """
    cfg = _load_ollama_config()
    return ChatOllama(
        model=cfg.get("fast_model", "qwen3:1.7b"),
        base_url=cfg.get("host", "http://localhost:11434"),
        temperature=temperature,
        num_predict=num_predict,
        keep_alive=_KEEP_ALIVE,
    )


def get_llm_creative(temperature: float = 0.3, num_predict: int = 2048) -> ChatOllama:
    """Get a ChatOllama instance for creative generation (reply drafting).
    num_predict=2048 accounts for Qwen3's thinking tokens (~500) + reply content (~500-1000).
    Thinking mode stays enabled for better reasoning quality.
    """
    cfg = _load_ollama_config()
    return ChatOllama(
        model=cfg.get("model", "qwen3:8b"),
        base_url=cfg.get("host", "http://localhost:11434"),
        temperature=temperature,
        num_predict=num_predict,
        keep_alive=_KEEP_ALIVE,
    )


def get_llm_with_retry(temperature: float = 0.1, num_predict: int = 2048):
    """Get LLM (8b) wrapped with retry logic for transient failures."""
    llm = get_llm(temperature=temperature, num_predict=num_predict)
    return llm.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def get_llm_fast_with_retry(temperature: float = 0.1, num_predict: int = 2048):
    """Get fast LLM (1.7b) wrapped with retry logic."""
    llm = get_llm_fast(temperature=temperature, num_predict=num_predict)
    return llm.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def get_llm_creative_with_retry(temperature: float = 0.3, num_predict: int = 2048):
    """Get creative LLM wrapped with retry logic."""
    llm = get_llm_creative(temperature=temperature, num_predict=num_predict)
    return llm.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def warmup_models(prime_prefixes: bool = True, verbose: bool = False) -> None:
    """
    Pre-load models into RAM and prime the prompt-prefix KV cache.

    This does two things:
    1. Ensures both qwen3:1.7b and qwen3:8b are resident (no cold-start reload)
    2. Runs a dummy classification-shaped prompt so the invariant prefix
       (system rules + few-shot examples) is already in the KV cache when
       the first real email arrives.

    Safe to call at process startup. Idempotent — Ollama will simply refresh
    the keep_alive timer if the model is already loaded.

    Cost: ~one classification round-trip per model (~10-15s on CPU).
    Benefit: The first email of a batch runs at "warm" speed instead of cold.
    """
    import requests
    from pathlib import Path

    cfg = _load_ollama_config()
    host = cfg.get("host", "http://localhost:11434")

    if verbose:
        print("[warmup] Loading models and priming prompt prefix cache...")

    # Load the actual classification prompt so we prime the REAL prefix
    prompt_path = BASE_DIR / "prompts" / "classify_intent.txt"
    if prime_prefixes and prompt_path.exists():
        prompt_prefix = prompt_path.read_text()
        # Truncate to the invariant part (before the EMAIL: section)
        # so we prime a stable prefix that all real requests will share.
        if "EMAIL:" in prompt_prefix:
            prompt_prefix = prompt_prefix.split("EMAIL:")[0]
        warmup_prompt = (
            prompt_prefix
            + "\nEMAIL:\nFrom: warmup@example.com\nSubject: warmup\nBody: warmup"
        )
    else:
        warmup_prompt = "hello"

    for model_key in ("fast_model", "model"):
        model_name = cfg.get(model_key, "qwen3:1.7b" if model_key == "fast_model" else "qwen3:8b")
        try:
            requests.post(
                f"{host}/api/generate",
                json={
                    "model": model_name,
                    "prompt": warmup_prompt,
                    "stream": False,
                    "keep_alive": _KEEP_ALIVE,
                    "options": {"num_predict": 3, "temperature": 0.1},
                },
                timeout=180,
            )
            if verbose:
                print(f"[warmup]   {model_name} ready")
        except Exception as e:
            if verbose:
                print(f"[warmup]   {model_name} failed: {e}")
