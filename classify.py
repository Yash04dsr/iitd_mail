"""
Two-stage email classification using Ollama (local LLM).

Stage 1: Intent classification (hiring / query / non_relevant)
Stage 2: Spam filter for hiring emails (genuine / spam)

Also includes rule-based pre-filters (domain checks etc.).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
PROMPTS_DIR = BASE_DIR / "prompts"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    with open(path, "r") as f:
        return f.read()


@dataclass
class ClassificationResult:
    intent: str  # hiring, query, non_relevant
    intent_confidence: float
    intent_reason: str
    is_genuine: Optional[bool] = None  # only set for hiring emails
    spam_confidence: Optional[float] = None
    spam_reason: Optional[str] = None
    domain_blocked: bool = False
    skipped: bool = False
    skip_reason: str = ""


def _call_ollama(prompt: str, model: str, host: str, timeout: int = 120) -> str:
    """Send a prompt to the local Ollama server and return the response text."""
    url = f"{host}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 256,
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {host}. "
            "Make sure Ollama is running: `ollama serve`"
        )
    except Exception as e:
        raise RuntimeError(f"Ollama request failed: {e}")


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from LLM response text."""
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _truncate_body(body: str, max_chars: int = 1500) -> str:
    if len(body) <= max_chars:
        return body
    return body[:max_chars] + "\n[... truncated ...]"


def is_domain_blocked(domain: str, blocked_domains: list[str]) -> bool:
    """Check if sender's email domain is a free/personal email provider."""
    return domain.lower() in [d.lower() for d in blocked_domains]


def classify_intent(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str,
    host: str,
    max_body_chars: int = 1500,
    timeout: int = 120,
) -> tuple[str, float, str]:
    """
    Stage 1: Classify email intent as hiring/query/non_relevant.
    Returns (category, confidence, reason).
    """
    prompt_template = _load_prompt("classify_intent")
    prompt = prompt_template.format(
        sender=sender,
        subject=subject or "(no subject)",
        body=_truncate_body(body, max_body_chars),
    )

    raw_response = _call_ollama(prompt, model, host, timeout)
    parsed = _extract_json(raw_response)

    category = parsed.get("category", "non_relevant").lower().strip()
    if category.startswith("hir"):
        category = "hiring"
    elif category.startswith("quer"):
        category = "query"
    elif category not in ("hiring", "query", "non_relevant"):
        category = "non_relevant"

    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "No reason provided")

    return category, confidence, reason


def classify_spam(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str,
    host: str,
    max_body_chars: int = 1500,
    timeout: int = 120,
) -> tuple[str, float, str]:
    """
    Stage 2: For hiring emails, classify as genuine or spam.
    Returns (verdict, confidence, reason).
    """
    prompt_template = _load_prompt("classify_spam")
    prompt = prompt_template.format(
        sender=sender,
        subject=subject or "(no subject)",
        body=_truncate_body(body, max_body_chars),
    )

    raw_response = _call_ollama(prompt, model, host, timeout)
    parsed = _extract_json(raw_response)

    verdict = parsed.get("verdict", "spam").lower().strip()
    if verdict.startswith("gen"):
        verdict = "genuine"
    elif verdict not in ("genuine", "spam"):
        verdict = "spam"

    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "No reason provided")

    return verdict, confidence, reason


def classify_email(
    sender: str,
    sender_domain: str,
    subject: str,
    body: str,
    *,
    is_reply: bool = False,
    config: dict | None = None,
) -> ClassificationResult:
    """
    Full two-stage classification pipeline for a single email.

    Skips emails that are replies (already being handled).
    Stage 1: intent classification.
    Stage 2 (hiring only): domain check + spam filter.
    """
    if config is None:
        config = _load_config()

    ollama_cfg = config.get("ollama", {})
    model = ollama_cfg.get("model", "phi3:mini")
    host = ollama_cfg.get("host", "http://localhost:11434")
    timeout = ollama_cfg.get("timeout", 120)
    class_cfg = config.get("classification", {})
    max_body = class_cfg.get("max_body_chars", 1500)
    blocked = config.get("blocked_domains", [])

    if is_reply:
        return ClassificationResult(
            intent="skipped",
            intent_confidence=1.0,
            intent_reason="Email is a reply in an existing thread",
            skipped=True,
            skip_reason="Reply/thread - already being handled",
        )

    intent, intent_conf, intent_reason = classify_intent(
        sender, subject, body,
        model=model, host=host, max_body_chars=max_body, timeout=timeout,
    )

    result = ClassificationResult(
        intent=intent,
        intent_confidence=intent_conf,
        intent_reason=intent_reason,
    )

    if intent != "hiring":
        return result

    if is_domain_blocked(sender_domain, blocked):
        result.domain_blocked = True
        result.is_genuine = False
        result.spam_confidence = 0.9
        result.spam_reason = f"Sender uses free/personal email domain: {sender_domain}"
        return result

    verdict, spam_conf, spam_reason = classify_spam(
        sender, subject, body,
        model=model, host=host, max_body_chars=max_body, timeout=timeout,
    )

    result.is_genuine = (verdict == "genuine")
    result.spam_confidence = spam_conf
    result.spam_reason = spam_reason

    return result


def classify_email_offline(
    sender: str,
    sender_domain: str,
    subject: str,
    body: str,
    *,
    is_reply: bool = False,
) -> ClassificationResult:
    """
    Convenience wrapper that loads config automatically.
    Use this for batch processing of emails from JSON exports.
    """
    config = _load_config()
    return classify_email(
        sender, sender_domain, subject, body,
        is_reply=is_reply, config=config,
    )
