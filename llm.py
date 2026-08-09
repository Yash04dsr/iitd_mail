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


@lru_cache(maxsize=1)
def _load_ollama_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    return config.get("ollama", {})


def get_llm(temperature: float = 0.1, num_predict: int = 1024) -> ChatOllama:
    """Get a ChatOllama instance with retry logic for structured tasks (classification, etc.)."""
    cfg = _load_ollama_config()
    return ChatOllama(
        model=cfg.get("model", "qwen3:8b"),
        base_url=cfg.get("host", "http://localhost:11434"),
        temperature=temperature,
        num_predict=num_predict,
    )


def get_llm_creative(temperature: float = 0.3, num_predict: int = 1024) -> ChatOllama:
    """Get a ChatOllama instance for creative generation (reply drafting).
    think=False disables Qwen3's internal reasoning tokens for direct output.
    """
    cfg = _load_ollama_config()
    return ChatOllama(
        model=cfg.get("model", "qwen3:8b"),
        base_url=cfg.get("host", "http://localhost:11434"),
        temperature=temperature,
        num_predict=num_predict,
        think=False,
    )


def get_llm_with_retry(temperature: float = 0.1, num_predict: int = 1024):
    """Get LLM wrapped with retry logic for transient failures."""
    llm = get_llm(temperature=temperature, num_predict=num_predict)
    return llm.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def get_llm_creative_with_retry(temperature: float = 0.3, num_predict: int = 1024):
    """Get creative LLM wrapped with retry logic."""
    llm = get_llm_creative(temperature=temperature, num_predict=num_predict)
    return llm.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )
