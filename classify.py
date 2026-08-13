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

from llm import get_llm_with_retry, get_llm_fast_with_retry

# Confidence threshold below which we escalate to the bigger model
_HYBRID_CONFIDENCE_THRESHOLD = 0.85

# Keywords that suggest a "non_relevant" prediction by the fast model
# might actually be a "iitd_notices" or "hiring" case worth re-checking
_NOTICE_KEYWORDS = {
    "hackathon", "workshop", "webinar", "seminar", "event",
    "conference", "share with students", "student outreach",
    "circulate to students", "invite students", "compete",
    "competition", "bootcamp",
}
_HIRING_KEYWORDS = {
    "hire", "hiring", "recruit", "recruitment", "placement",
    "internship", "intern", "campus", "candidates", "openings",
    "positions", "roles", "vacancy", "job",
}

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


# ─── LangChain chain builders (cached as singletons) ─────────────────────────

_INTENT_PROMPT = None
_SPAM_PROMPT = None
_INTENT_PARSER = None
_SPAM_PARSER = None
_INTENT_CHAIN_FAST = None
_INTENT_CHAIN_ACCURATE = None
_SPAM_CHAIN_FAST = None
_SPAM_CHAIN_ACCURATE = None


def _get_intent_prompt():
    global _INTENT_PROMPT
    if _INTENT_PROMPT is None:
        _INTENT_PROMPT = ChatPromptTemplate.from_template(_load_prompt("classify_intent"))
    return _INTENT_PROMPT


def _get_spam_prompt():
    global _SPAM_PROMPT
    if _SPAM_PROMPT is None:
        _SPAM_PROMPT = ChatPromptTemplate.from_template(_load_prompt("classify_spam"))
    return _SPAM_PROMPT


def _get_intent_parser():
    global _INTENT_PARSER
    if _INTENT_PARSER is None:
        _INTENT_PARSER = JsonOutputParser(pydantic_object=IntentClassification)
    return _INTENT_PARSER


def _get_spam_parser():
    global _SPAM_PARSER
    if _SPAM_PARSER is None:
        _SPAM_PARSER = JsonOutputParser(pydantic_object=SpamClassification)
    return _SPAM_PARSER


def _build_intent_chain(fast: bool = False):
    """Build the intent classification chain (cached).
    fast=True uses qwen3:1.7b (~4.7x faster), False uses qwen3:8b (higher accuracy).
    """
    global _INTENT_CHAIN_FAST, _INTENT_CHAIN_ACCURATE
    if fast:
        if _INTENT_CHAIN_FAST is None:
            llm = get_llm_fast_with_retry(temperature=0.1, num_predict=2048)
            _INTENT_CHAIN_FAST = _get_intent_prompt() | llm | _get_intent_parser()
        return _INTENT_CHAIN_FAST
    else:
        if _INTENT_CHAIN_ACCURATE is None:
            llm = get_llm_with_retry(temperature=0.1, num_predict=2048)
            _INTENT_CHAIN_ACCURATE = _get_intent_prompt() | llm | _get_intent_parser()
        return _INTENT_CHAIN_ACCURATE


def _build_spam_chain(fast: bool = False):
    """Build the spam classification chain (cached)."""
    global _SPAM_CHAIN_FAST, _SPAM_CHAIN_ACCURATE
    if fast:
        if _SPAM_CHAIN_FAST is None:
            llm = get_llm_fast_with_retry(temperature=0.1, num_predict=2048)
            _SPAM_CHAIN_FAST = _get_spam_prompt() | llm | _get_spam_parser()
        return _SPAM_CHAIN_FAST
    else:
        if _SPAM_CHAIN_ACCURATE is None:
            llm = get_llm_with_retry(temperature=0.1, num_predict=2048)
            _SPAM_CHAIN_ACCURATE = _get_spam_prompt() | llm | _get_spam_parser()
        return _SPAM_CHAIN_ACCURATE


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


def _should_escalate_intent(category: str, confidence: float, subject: str, body: str) -> bool:
    """
    Decide if the fast model's answer needs verification by the accurate model.

    Escalate when:
    - Confidence below threshold (fast model uncertain)
    - Fast model says non_relevant BUT body contains hiring or notice keywords
      (fast model tends to miss the nuance between "share with students" vs "spam")
    """
    if confidence < _HYBRID_CONFIDENCE_THRESHOLD:
        return True

    if category == "non_relevant":
        text = f"{subject} {body}".lower()
        if any(kw in text for kw in _NOTICE_KEYWORDS):
            return True
        if any(kw in text for kw in _HIRING_KEYWORDS):
            return True

    return False


# ─── Classification functions ─────────────────────────────────────────────────

def is_domain_blocked(domain: str, blocked_domains: list[str]) -> bool:
    """Check if sender's email domain is a free/personal email provider."""
    return domain.lower() in [d.lower() for d in blocked_domains]


def _normalize_category(raw: str) -> str:
    """Normalize category variations to one of the 4 canonical values."""
    category = raw.lower().strip()
    if category.startswith("hir"):
        return "hiring"
    if category.startswith("quer"):
        return "query"
    if "notice" in category or category.startswith("iitd"):
        return "iitd_notices"
    if category in ("hiring", "query", "iitd_notices", "non_relevant"):
        return category
    return "non_relevant"


def _invoke_intent_chain(chain, sender: str, subject: str, body: str, max_body_chars: int) -> dict:
    """Invoke chain with fallback to manual JSON extraction if parsing fails."""
    try:
        result = chain.invoke({
            "sender": sender,
            "subject": subject or "(no subject)",
            "body": _truncate_body(body, max_body_chars),
        })
        return result if isinstance(result, dict) else _extract_json_fallback(str(result))
    except Exception:
        return {}


def classify_intent(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str = "",
    host: str = "",
    max_body_chars: int = 1500,
    timeout: int = 120,
    use_hybrid: bool = True,
) -> tuple[str, float, str]:
    """
    Stage 1: Classify email intent using hybrid fast->accurate model strategy.

    1. Run fast model (qwen3:1.7b) first
    2. Check if answer is confident and unambiguous
    3. If NOT, escalate to accurate model (qwen3:8b)

    Returns (category, confidence, reason).
    """
    # Try fast model first
    if use_hybrid:
        fast_chain = _build_intent_chain(fast=True)
        parsed = _invoke_intent_chain(fast_chain, sender, subject, body, max_body_chars)

        if parsed:
            category = _normalize_category(parsed.get("category", "non_relevant"))
            confidence = float(parsed.get("confidence", 0.5))
            reason = parsed.get("reason", "No reason provided")

            # Check if we can trust the fast model's answer
            if not _should_escalate_intent(category, confidence, subject, body):
                return category, confidence, reason
            # Otherwise, fall through and re-run with accurate model

    # Accurate model (either as primary or escalation)
    accurate_chain = _build_intent_chain(fast=False)
    parsed = _invoke_intent_chain(accurate_chain, sender, subject, body, max_body_chars)
    if not parsed:
        parsed = {}

    category = _normalize_category(parsed.get("category", "non_relevant"))
    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "No reason provided")

    return category, confidence, reason


def _normalize_verdict(raw: str) -> str:
    verdict = raw.lower().strip()
    if verdict.startswith("gen"):
        return "genuine"
    if verdict in ("genuine", "spam"):
        return verdict
    return "spam"


def _invoke_spam_chain(chain, sender: str, subject: str, body: str, max_body_chars: int) -> dict:
    try:
        result = chain.invoke({
            "sender": sender,
            "subject": subject or "(no subject)",
            "body": _truncate_body(body, max_body_chars),
        })
        return result if isinstance(result, dict) else _extract_json_fallback(str(result))
    except Exception:
        return {}


def classify_spam(
    sender: str,
    subject: str,
    body: str,
    *,
    model: str = "",
    host: str = "",
    max_body_chars: int = 1500,
    timeout: int = 120,
    use_hybrid: bool = True,
) -> tuple[str, float, str]:
    """
    Stage 2: For hiring emails, classify as genuine or spam.
    Uses hybrid fast->accurate model strategy (like intent classification).
    Returns (verdict, confidence, reason).
    """
    # Try fast model first
    if use_hybrid:
        fast_chain = _build_spam_chain(fast=True)
        parsed = _invoke_spam_chain(fast_chain, sender, subject, body, max_body_chars)

        if parsed:
            verdict = _normalize_verdict(parsed.get("verdict", "spam"))
            confidence = float(parsed.get("confidence", 0.5))
            reason = parsed.get("reason", "No reason provided")

            # Trust the fast model only if confident
            if confidence >= _HYBRID_CONFIDENCE_THRESHOLD:
                return verdict, confidence, reason

    # Escalate to accurate model
    accurate_chain = _build_spam_chain(fast=False)
    parsed = _invoke_spam_chain(accurate_chain, sender, subject, body, max_body_chars)
    if not parsed:
        parsed = {}

    verdict = _normalize_verdict(parsed.get("verdict", "spam"))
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
    - Phrase-based signals (alumni / fresh graduates / recent grads) that imply
      already-graduated candidates = off-batch, even without a year mentioned
    """
    text = f"{subject} {body}".lower()

    fte_keywords = {
        "immediate joining", "immediate hire", "join immediately",
        "pass-out", "pass out", "passout", "fresher",
        "graduate engineer trainee", "get ", "full-time", "full time",
        "experienced hire", "fill this position promptly",
        "fill the position", "looking to fill", "starting salary",
        "fully remote", "remote position",
    }
    has_fte_signal = any(kw in text for kw in fte_keywords)

    # ── Phrase-based off-batch signals (no year needed) ─────────────────
    # These phrases explicitly refer to people who have ALREADY graduated,
    # which is definitionally off-batch for the current placement season.
    strong_alumni_phrases = (
        "recent alumni", "your alumni", "share with alumni", "alumni network",
        "alumni notice", "graduated students", "recently graduated",
        "past graduates", "already graduated", "alumni or graduating",
        "recent grads", "recent graduates", "our alumni",
    )
    if any(phrase in text for phrase in strong_alumni_phrases):
        return True

    # Vague "fresh/new graduates" phrasing implies already-graduated candidates
    # (in Indian English usage). If combined with FTE + no on-season anchor,
    # treat as off-batch. On-season emails typically anchor on "2027 batch" or
    # "final year students".
    vague_grad_phrases = ("fresh graduate", "new graduate", "graduating student")
    on_season_anchors = (
        "2027", "current batch", "graduating batch of 2027", "batch of 2027",
        "final year", "pre-final year", "prefinal", "8th sem", "penultimate",
    )
    has_vague_grad = any(p in text for p in vague_grad_phrases)
    has_onseason_anchor = any(a in text for a in on_season_anchors)
    if has_vague_grad and has_fte_signal and not has_onseason_anchor:
        return True

    # ── Year-based detection (existing logic) ────────────────────────────
    off_batch_years = {"2024", "2025"}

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
