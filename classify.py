"""
Two-stage email classification using LangChain + Ollama.

Stage 1: Intent classification (hiring / query / iitd_notices / non_relevant)
Stage 2: Spam filter for hiring emails (genuine / spam)

Uses ChatPromptTemplate + PydanticOutputParser for structured, reliable output.
Also includes rule-based pre-filters (domain checks, off-batch detection).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from llm import get_llm_with_retry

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


# ─── Pydantic schemas for structured output ──────────────────────────────────

class IntentClassification(BaseModel):
    """Schema for email intent classification output."""
    category: str = Field(description="One of: hiring, query, iitd_notices, non_relevant")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    reason: str = Field(description="One-line explanation for the classification")


class SpamClassification(BaseModel):
    """Schema for spam/genuine classification output."""
    verdict: str = Field(description="One of: genuine, spam")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    reason: str = Field(description="One-line explanation for the verdict")


@dataclass
class ClassificationResult:
    intent: str  # hiring, query, iitd_notices, non_relevant
    intent_confidence: float
    intent_reason: str
    is_genuine: Optional[bool] = None
    spam_confidence: Optional[float] = None
    spam_reason: Optional[str] = None
    domain_blocked: bool = False
    skipped: bool = False
    skip_reason: str = ""
    draft_variant: str = ""  # hiring, hiring_off_batch, query, iitd_notices


# ─── LangChain chain builders ────────────────────────────────────────────────

def _build_intent_chain():
    """Build the intent classification chain with structured output parsing."""
    prompt_text = _load_prompt("classify_intent")
    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm = get_llm_with_retry(temperature=0.1, num_predict=1024)
    parser = JsonOutputParser(pydantic_object=IntentClassification)
    return prompt | llm | parser


def _build_spam_chain():
    """Build the spam classification chain with structured output parsing."""
    prompt_text = _load_prompt("classify_spam")
    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm = get_llm_with_retry(temperature=0.1, num_predict=1024)
    parser = JsonOutputParser(pydantic_object=SpamClassification)
    return prompt | llm | parser


# ─── Parsing helpers ──────────────────────────────────────────────────────────

def _clean_llm_response(text: str) -> str:
    """Strip Qwen3 thinking tags and clean response."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text


def _extract_json_fallback(text: str) -> dict:
    """Fallback JSON extraction when parser fails."""
    cleaned = _clean_llm_response(text)
    match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {}


def _truncate_body(body: str, max_chars: int = 1500) -> str:
    if len(body) <= max_chars:
        return body
    return body[:max_chars] + "\n[... truncated ...]"


# ─── Classification functions ─────────────────────────────────────────────────

def is_domain_blocked(domain: str, blocked_domains: list[str]) -> bool:
    """Check if sender's email domain is a free/personal email provider."""
    return domain.lower() in [d.lower() for d in blocked_domains]


def classify_intent(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str = "",
    host: str = "",
    max_body_chars: int = 1500,
    timeout: int = 120,
) -> tuple[str, float, str]:
    """
    Stage 1: Classify email intent using LangChain chain.
    Returns (category, confidence, reason).
    """
    chain = _build_intent_chain()

    try:
        result = chain.invoke({
            "sender": sender,
            "subject": subject or "(no subject)",
            "body": _truncate_body(body, max_body_chars),
        })
        if isinstance(result, dict):
            parsed = result
        else:
            parsed = _extract_json_fallback(str(result))
    except Exception as e:
        # Fallback: try raw LLM call and parse manually
        try:
            from llm import get_llm
            llm = get_llm(temperature=0.1, num_predict=1024)
            prompt_text = _load_prompt("classify_intent")
            formatted = prompt_text.format(
                sender=sender,
                subject=subject or "(no subject)",
                body=_truncate_body(body, max_body_chars),
            )
            response = llm.invoke(formatted)
            raw_text = response.content if hasattr(response, 'content') else str(response)
            parsed = _extract_json_fallback(raw_text)
        except Exception:
            parsed = {}

    category = parsed.get("category", "non_relevant").lower().strip()
    if category.startswith("hir"):
        category = "hiring"
    elif category.startswith("quer"):
        category = "query"
    elif "notice" in category or category.startswith("iitd"):
        category = "iitd_notices"
    elif category not in ("hiring", "query", "iitd_notices", "non_relevant"):
        category = "non_relevant"

    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "No reason provided")

    return category, confidence, reason


def classify_spam(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str = "",
    host: str = "",
    max_body_chars: int = 1500,
    timeout: int = 120,
) -> tuple[str, float, str]:
    """
    Stage 2: For hiring emails, classify as genuine or spam.
    Returns (verdict, confidence, reason).
    """
    chain = _build_spam_chain()

    try:
        result = chain.invoke({
            "sender": sender,
            "subject": subject or "(no subject)",
            "body": _truncate_body(body, max_body_chars),
        })
        if isinstance(result, dict):
            parsed = result
        else:
            parsed = _extract_json_fallback(str(result))
    except Exception:
        try:
            from llm import get_llm
            llm = get_llm(temperature=0.1, num_predict=1024)
            prompt_text = _load_prompt("classify_spam")
            formatted = prompt_text.format(
                sender=sender,
                subject=subject or "(no subject)",
                body=_truncate_body(body, max_body_chars),
            )
            response = llm.invoke(formatted)
            raw_text = response.content if hasattr(response, 'content') else str(response)
            parsed = _extract_json_fallback(raw_text)
        except Exception:
            parsed = {}

    verdict = parsed.get("verdict", "spam").lower().strip()
    if verdict.startswith("gen"):
        verdict = "genuine"
    elif verdict not in ("genuine", "spam"):
        verdict = "spam"

    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "No reason provided")

    return verdict, confidence, reason


def _detect_off_batch(subject: str, body: str, config: dict) -> bool:
    """
    Detect if a hiring email targets batches outside the current OCS season.

    Season 2026-27 rules:
    - Internship: graduating 2026 batch only
    - Placement/FTE: graduating 2027 batch only
    - Any explicit mention of earlier batches (2024, 2025) for FTE/placement = off-batch
    - 2026 batch for FTE/placement (not internship) = off-batch
    """
    text = f"{subject} {body}".lower()

    off_batch_years = {"2024", "2025"}
    fte_keywords = {
        "immediate joining", "immediate hire", "join immediately",
        "pass-out", "pass out", "passout", "fresher",
        "graduate engineer trainee", "get ", "full-time", "full time",
        "experienced hire",
    }

    season_refs = re.findall(r"(?:season|session|placement)\s*\d{4}\s*[-–]\s*\d{2,4}", text)
    cleaned_text = text
    for ref in season_refs:
        cleaned_text = cleaned_text.replace(ref, "")

    batch_contexts = re.findall(
        r"(?:batch|pass[- ]?out|graduating|eligible\s+batch|batches?)[:\s]*.*?(\d{4})", cleaned_text
    )
    explicit_batch_years = set(batch_contexts)

    standalone_years = set()
    for year in ["2022", "2023", "2024", "2025", "2026"]:
        if year in cleaned_text:
            standalone_years.add(year)

    found_years = explicit_batch_years | standalone_years
    if not found_years:
        return False

    has_fte_signal = any(kw in text for kw in fte_keywords)

    explicitly_off = found_years & off_batch_years
    if explicitly_off and has_fte_signal:
        return True

    if "2026" in found_years and has_fte_signal:
        if "2027" not in text and "intern" not in text:
            return True

    batch_range_pattern = re.findall(r"(\d{4})\s*[-–/&]\s*(\d{4})", cleaned_text)
    for start, end in batch_range_pattern:
        s, e = int(start), int(end)
        if s >= 2020 and e >= 2020 and s < 2027 and e <= 2026 and has_fte_signal:
            return True

    return False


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
    Stage 1: intent classification via LangChain chain.
    Stage 2 (hiring only): domain check + spam filter.
    """
    if config is None:
        config = _load_config()

    ollama_cfg = config.get("ollama", {})
    model = ollama_cfg.get("model", "qwen3:8b")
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

    if intent == "iitd_notices":
        result.draft_variant = "iitd_notices"
        return result

    if intent == "query":
        result.draft_variant = "query"
        return result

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

    if result.is_genuine:
        if _detect_off_batch(subject, body, config):
            result.draft_variant = "hiring_off_batch"
        else:
            result.draft_variant = "hiring"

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
