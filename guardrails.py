"""
Post-generation guardrails for OCS email triage.

1. Restricted topic detection — prevents leaking sensitive data
2. Grounding check — flags claims not supported by retrieved context
3. Confidence-based fallback — detects low-confidence retrieval
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


@dataclass
class GuardrailResult:
    passed: bool
    violations: list[str]
    warnings: list[str]
    needs_human_review: bool = False


_RESTRICTED_PATTERNS = [
    (r'\b\d+\.?\d*\s*(?:LPA|lpa|lakhs?|crore|CTC)\b', "Specific salary/CTC figure detected"),
    (r'\b\d{1,3}(?:\.\d+)?\s*%', "Percentage figure detected (may be placement rate)"),
    (r'\b(?:average|median|mean)\s+(?:CTC|salary|package|compensation)', "Statistical salary reference"),
    (r'\b(?:placement|offer)\s+(?:rate|percentage|ratio)', "Placement rate reference"),
    (r'\b\d+\s+(?:offers?|selections?)\s+(?:from|by|at)', "Specific offer count"),
    (r'\b(?:list of|names? of)\s+(?:companies|firms|recruiters)', "Company list disclosure"),
    (r'\b(?:student|candidate)\s+(?:phone|mobile|contact|address|grade|CGPA|CPI)', "Student personal data"),
]

_NUMBER_PATTERN = re.compile(r'\b\d{2,}\b')
_DATE_PATTERN = re.compile(r'\b(?:\d{1,2}(?:st|nd|rd|th)?\s+\w+\s+\d{4}|\w+\s+\d{4})\b')
_PERCENTAGE_PATTERN = re.compile(r'\b\d+(?:\.\d+)?%')


def check_restricted_topics(
    reply_text: str,
    config: dict | None = None,
) -> list[str]:
    """Check if the reply contains restricted topic references."""
    if config is None:
        config = _load_config()

    violations = []

    for pattern, description in _RESTRICTED_PATTERNS:
        if re.search(pattern, reply_text, re.IGNORECASE):
            violations.append(description)

    restricted_topics = config.get("restricted_topics", [])
    reply_lower = reply_text.lower()
    for topic in restricted_topics:
        topic_keywords = topic.lower().split()
        if len(topic_keywords) >= 3:
            if all(kw in reply_lower for kw in topic_keywords[:3]):
                violations.append(f"Restricted topic match: '{topic}'")

    return violations


def check_grounding(
    reply_text: str,
    retrieved_chunks: list[dict],
    strict: bool = False,
) -> list[str]:
    """
    Check if claims in the reply are grounded in retrieved context.

    Flags specific numbers, dates, and percentages that don't appear
    in the source chunks.
    """
    warnings = []

    context_text = " ".join(chunk["text"] for chunk in retrieved_chunks)
    context_lower = context_text.lower()

    numbers_in_reply = _NUMBER_PATTERN.findall(reply_text)
    for num in numbers_in_reply:
        if num not in context_text and int(num) not in (2026, 2027, 2025, 2024):
            if strict:
                warnings.append(f"Number '{num}' not found in retrieved context")

    percentages_in_reply = _PERCENTAGE_PATTERN.findall(reply_text)
    for pct in percentages_in_reply:
        if pct not in context_text:
            warnings.append(f"Percentage '{pct}' not found in retrieved context — possible hallucination")

    dates_in_reply = _DATE_PATTERN.findall(reply_text)
    for date_str in dates_in_reply:
        date_lower = date_str.lower()
        if date_lower not in context_lower:
            core_parts = re.findall(r'\w+', date_str)
            if not any(part.lower() in context_lower for part in core_parts if len(part) > 3):
                warnings.append(f"Date '{date_str}' not found in retrieved context")

    return warnings


def check_retrieval_confidence(
    retrieved_chunks: list[dict],
    min_score_threshold: float = 0.1,
) -> bool:
    """
    Check if retrieval results are confident enough to generate a reply.

    Returns True if confidence is sufficient, False if we should add a disclaimer.
    """
    if not retrieved_chunks:
        return False

    top_score = retrieved_chunks[0].get("score", 0)
    return top_score >= min_score_threshold


def run_guardrails(
    reply_text: str,
    retrieved_chunks: list[dict],
    config: dict | None = None,
) -> GuardrailResult:
    """
    Run all guardrail checks on a generated reply.

    Returns a GuardrailResult indicating whether the reply is safe to send.
    """
    if config is None:
        config = _load_config()

    violations = check_restricted_topics(reply_text, config)
    warnings = check_grounding(reply_text, retrieved_chunks)
    confidence_ok = check_retrieval_confidence(retrieved_chunks)

    if not confidence_ok:
        warnings.append("Low retrieval confidence — reply may not be well-grounded in policy documents")

    needs_review = len(violations) > 0 or len(warnings) >= 3
    passed = len(violations) == 0

    return GuardrailResult(
        passed=passed,
        violations=violations,
        warnings=warnings,
        needs_human_review=needs_review,
    )
