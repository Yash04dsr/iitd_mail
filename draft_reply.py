"""
Generate draft replies for classified emails using LangChain LCEL chains.

- Hiring emails: LLM-generated context-aware reply via LCEL chain with retry + fallback.
- Query emails: RAG-powered LLM response via retriever | prompt | llm | parser chain.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from llm import get_llm_creative_with_retry

load_dotenv()

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
PROMPTS_DIR = BASE_DIR / "prompts"


_ROLE_DISPLAY = {
    "ctm": "CTM",
    "exe": "Executive",
}


def _get_looping_pool(config: dict) -> list[dict]:
    """Build the pool of CTMs + EXEs eligible for round-robin assignment."""
    team = config.get("team", {})
    roles = config.get("looping_roles", ["ctm", "exe"])
    pool = []
    for role in roles:
        for member in team.get(role, []):
            member_with_role = dict(member)
            member_with_role["role"] = _ROLE_DISPLAY.get(role, role.upper())
            pool.append(member_with_role)
    return pool


def _pick_next_contact(config: dict) -> dict:
    """Pick the next team member with the fewest assignments (round-robin)."""
    pool = _get_looping_pool(config)
    if not pool:
        return {"name": "OCS Team", "email": "ocs@iitd.ac.in", "phone": "+91-7499547803"}

    tracker_path = BASE_DIR / config.get("assignment_tracker_file", "assignment_tracker.json")

    counts: dict[str, int] = {}
    if tracker_path.exists():
        try:
            counts = json.loads(tracker_path.read_text())
        except (json.JSONDecodeError, OSError):
            counts = {}

    pool_emails = {m["email"] for m in pool}
    counts = {k: v for k, v in counts.items() if k in pool_emails}

    for m in pool:
        counts.setdefault(m["email"], 0)

    min_count = min(counts.values())
    candidates = [m for m in pool if counts[m["email"]] == min_count]
    import random
    chosen = random.choice(candidates)

    counts[chosen["email"]] = counts.get(chosen["email"], 0) + 1
    tracker_path.write_text(json.dumps(counts, indent=2))

    return chosen

_TIMELINE_BLOCK = """OCS Timeline 2026-27 (Tentative):
- Company Registrations: Open (started 18th June 2026)
- Internship Pre-Processes Start: Mid-July 2026
- Internship Offline Pre-Processes Start: 19th July 2026
- Internship Interviews Start: 1st August 2026
- Placement Pre-Processes Start: Mid-September 2026
- Student Blackout Period: 8th – 26th November 2026
- Placement Interviews (Phase 1): 1st – 20th December 2026
- Internship/Placement Processes Continue: Mid-January 2027 onwards"""

_TIMELINE_KEYWORDS = {
    "timeline", "schedule", "dates", "when do", "when does", "when are",
    "when is", "interviews start", "pre-process",
}

_QUERY_SIGNOFF = """Looping in {contact_name} ({contact_role}@OCS IIT Delhi, {contact_phone}) for any further queries or assistance.

---

Warm Regards,
Office of Career Services, IIT Delhi"""

_PORTAL_URL = "https://ocs.iitd.ac.in/portal/recruiter/auth"
_TUTORIAL_URL = "https://owncloud.iitd.ac.in/nextcloud/index.php/s/8WAXMCBZ63zqiaP"

_MISSING_LINKS_BLOCK = """To proceed further, kindly register on the OCS Recruiter Portal and create the relevant notification form (INF for internships / JNF for full-time roles):
Recruiter Portal: {portal}
Registration & INF/JNF Creation Tutorial: {tutorial}"""


def _ensure_links(text: str) -> str:
    """If the LLM missed portal/tutorial links, inject them before sign-off."""
    has_portal = _PORTAL_URL in text
    has_tutorial = _TUTORIAL_URL in text
    if has_portal and has_tutorial:
        return text
    if not has_portal and not has_tutorial:
        return text + "\n\n" + _MISSING_LINKS_BLOCK.format(
            portal=_PORTAL_URL, tutorial=_TUTORIAL_URL)
    if not has_portal:
        return text + "\n\nRecruiter Portal: " + _PORTAL_URL
    return text + "\n\nRegistration Tutorial: " + _TUTORIAL_URL

_HIRING_SIGNOFF_FULL = """Registration & Resources:
Recruiter Portal: https://ocs.iitd.ac.in/portal/recruiter/auth
Registration & INF/JNF Creation Tutorial: https://owncloud.iitd.ac.in/nextcloud/index.php/s/8WAXMCBZ63zqiaP

Please let us know once the registration is completed, and we'll take this forward.

Looping in {contact_name} ({contact_role}@OCS IIT Delhi, {contact_phone}) for any further queries or assistance.

---

Warm Regards,
Office of Career Services, IIT Delhi"""

_HIRING_SIGNOFF_CONTACT_ONLY = """Please let us know once the registration is completed, and we'll take this forward.

Looping in {contact_name} ({contact_role}@OCS IIT Delhi, {contact_phone}) for any further queries or assistance.

---

Warm Regards,
Office of Career Services, IIT Delhi"""


def _get_hiring_signoff(reply_body: str, contact: dict) -> str:
    """Return appropriate signoff — skip links section if already present in body."""
    has_portal = _PORTAL_URL in reply_body
    has_tutorial = _TUTORIAL_URL in reply_body
    fmt = dict(
        contact_name=contact["name"],
        contact_role=contact.get("role", "Team Member"),
        contact_phone=contact["phone"],
    )
    if has_portal and has_tutorial:
        return _HIRING_SIGNOFF_CONTACT_ONLY.format(**fmt)
    return _HIRING_SIGNOFF_FULL.format(**fmt)


def _needs_timeline(subject: str, body: str) -> bool:
    """Check if the query is explicitly asking about timeline/dates."""
    text = f"{subject} {body}".lower()
    if "timeline" in text or "schedule" in text:
        return True
    return sum(1 for kw in _TIMELINE_KEYWORDS if kw in text) >= 2


HIRING_REPLY_TEMPLATE = """Dear {greeting_name},

Thank you for reaching out to the Office of Career Services, IIT Delhi regarding {opportunity_context}.

To move forward with circulating this opportunity through the IIT Delhi Office of Career Services, you would need to register on the IIT Delhi Recruiter Portal and create an INF (Internship Notification Form) / JNF (Job Notification Form) for the role. Once the registration and submission are completed, our team will review the listing and help take it live for students.

""" + _HIRING_SIGNOFF_FULL


HIRING_OFF_BATCH_TEMPLATE = """Dear {greeting_name},

Thank you for reaching out to the Office of Career Services, IIT Delhi regarding {opportunity_context}.

For clarity on eligibility for the current 2026-27 season:
- Internship hiring through OCS is for the graduating 2026 batch.
- Placement (full-time) hiring through OCS is for the graduating 2027 batch.

Could you please confirm whether you would like to hire from the currently eligible graduating batch(es) for this season? If yes, we can proceed with the formal OCS process — kindly register on the IIT Delhi Recruiter Portal and create an INF (for internships) / JNF (for full-time roles), after which our team can review and take it forward for students.

If you are specifically looking only for alumni / earlier graduating batches (outside the season above), please note that such opportunities are not facilitated via OCS campus processes. In that case, we may be able to help float the opportunity through IIT Delhi / Alumni notices — provided you share an application link and/or a point of contact from your end in your reply, so that students/alumni can apply directly. OCS will not run the selection process for alumni notices.

Registration & Resources (if proceeding for the eligible batch via OCS):
Recruiter Portal: https://ocs.iitd.ac.in/portal/recruiter/auth
Registration & INF/JNF Creation Tutorial: https://owncloud.iitd.ac.in/nextcloud/index.php/s/8WAXMCBZ63zqiaP

Please reply with your preference (eligible-batch OCS process vs alumni notice float), and we'll take this forward accordingly.

Looping in {contact_name} ({contact_role}@OCS IIT Delhi, {contact_phone}) for any further queries or assistance.

---

Warm Regards,
Office of Career Services, IIT Delhi"""


@dataclass
class DraftReply:
    to: str
    subject: str
    body: str
    cc: str = ""
    in_reply_to: str = ""
    references: str = ""
    reply_type: str = ""  # hiring / query


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    with open(path, "r") as f:
        return f.read()


_MAX_CONTEXT_TOKENS = 6000
_PROMPT_OVERHEAD_TOKENS = 1800


def _estimate_tokens(text: str) -> int:
    """Approximate token count (chars / 4)."""
    return len(text) // 4


def _trim_context(chunks_text: str, email_body: str, max_total: int = _MAX_CONTEXT_TOKENS) -> str:
    """Trim retrieved context if total prompt would exceed token budget."""
    email_tokens = _estimate_tokens(email_body)
    context_tokens = _estimate_tokens(chunks_text)
    total = _PROMPT_OVERHEAD_TOKENS + context_tokens + email_tokens

    if total <= max_total:
        return chunks_text

    budget_for_context = max_total - _PROMPT_OVERHEAD_TOKENS - email_tokens
    if budget_for_context < 200:
        budget_for_context = 200

    sections = chunks_text.split("\n\n[Source:")
    trimmed = sections[0]
    for section in sections[1:]:
        candidate = trimmed + "\n\n[Source:" + section
        if _estimate_tokens(candidate) > budget_for_context:
            break
        trimmed = candidate

    return trimmed


def _strip_think_tags(text: str) -> str:
    """Remove Qwen3 thinking tags from LLM output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_name_from_sender(sender_raw: str) -> str:
    """Try to extract a human-readable name from the From header."""
    name_match = re.match(r'^"?([^"<]+)"?\s*<', sender_raw)
    if name_match:
        name = name_match.group(1).strip()
        if name and not re.match(r'^[\w.+-]+@', name):
            return name

    email_match = re.search(r'([\w.+-]+)@', sender_raw)
    if email_match:
        local = email_match.group(1)
        parts = re.split(r'[._]', local)
        return " ".join(p.capitalize() for p in parts if len(p) > 1)

    return "Team"


def _quote_original(sender_raw: str, date: str, body: str) -> str:
    """Format the original email as a quoted reply block."""
    lines = body.strip().splitlines()
    quoted = "\n".join(f"> {line}" for line in lines)
    header = f"On {date}, {sender_raw} wrote:"
    return f"\n\n{header}\n>\n{quoted}"


def _extract_opportunity_context(subject: str, body: str) -> str:
    """Try to extract what the opportunity is about from subject/body."""
    if subject:
        cleaned = re.sub(r'^(re:|fwd?:)\s*', '', subject, flags=re.IGNORECASE).strip()
        if cleaned:
            return f'"{cleaned}"'
    return "campus recruitment opportunities"


def _strip_llm_signoff(text: str) -> str:
    """Remove any sign-off the LLM generated so we can append our standard one.

    Uses two matchers:
    - STRONG markers (unambiguous sign-off keywords) — match anywhere in a line
    - WEAK markers (mentions of IIT Delhi / OCS, common in body text) — match only
      when they START the line, to avoid stripping content sentences like
      "Thank you for reaching out to the Office of Career Services...".

    Also skips the strip entirely if it would delete >70% of the content,
    which indicates the matcher misfired (LLM output was mostly body).
    """
    text = re.sub(
        r"\[.*?(?:Table|Timeline|Not included|placeholder).*?\]",
        "", text, flags=re.IGNORECASE,
    )
    lines = text.rstrip().splitlines()
    strong_markers = (
        "warm regards", "best regards", "kind regards", "sincerely",
        "regards,", "thanks,", "thank you,",
        "[your name]", "[your position]", "[signature]",
    )
    weak_line_starts = (
        "office of career", "ocs iit", "iit delhi", "career services,",
        "contact:", "linkedin:", "+91",
    )

    cut = len(lines)
    # Only scan the LAST 6 lines (sign-offs are always at the tail)
    for i in range(len(lines) - 1, max(len(lines) - 6, -1), -1):
        low = lines[i].strip().lower()
        if not low:
            continue
        is_strong = any(s in low for s in strong_markers)
        is_weak = any(low.startswith(s) for s in weak_line_starts)
        if is_strong or is_weak:
            cut = i
        else:
            break

    stripped = "\n".join(lines[:cut]).rstrip()

    # Safety net: if stripping deleted too much, keep the original.
    # A legitimate sign-off strip removes <30% of the content.
    if len(text.strip()) > 200 and len(stripped) < len(text.strip()) * 0.3:
        return text.rstrip()

    return stripped


# ─── LCEL Chain for Hiring Reply Generation ───────────────────────────────────

def _build_hiring_chain(prompt_name: str):
    """Build an LCEL chain for hiring reply generation.

    num_predict=2048 is required because Qwen3's "thinking" mode consumes
    up to ~500 tokens of internal reasoning BEFORE emitting content.
    With num_predict=512, we'd get near-empty replies (already seen in prod).
    """
    prompt_text = _load_prompt(prompt_name)
    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm = get_llm_creative_with_retry(temperature=0.3, num_predict=2048)
    parser = StrOutputParser()
    strip_tags = RunnableLambda(_strip_think_tags)

    return prompt | llm | parser | strip_tags


def _generate_smart_hiring_reply(
    prompt_name: str,
    sender_raw: str,
    sender_email: str,
    subject: str,
    body: str,
    message_id: str,
    references: list[str] | None,
    date: str,
    config: dict,
    reply_type: str,
) -> DraftReply:
    """Generate an LLM-powered context-aware reply for hiring emails via LCEL chain."""
    contact = _pick_next_contact(config)
    greeting_name = _extract_name_from_sender(sender_raw)

    # Retrieve relevant context using the hybrid retriever
    from knowledge_base import retrieve
    query_text = f"{subject or ''} {body[:300]}"
    rag_results = retrieve(query_text, top_k=3, config=config, use_query_expansion=False)
    knowledge = "\n\n".join(f"[Source: {r['source']}]\n{r['text']}" for r in rag_results)
    knowledge = _trim_context(knowledge, body[:1500])

    # Run LCEL chain
    chain = _build_hiring_chain(prompt_name)

    try:
        reply_body = chain.invoke({
            "knowledge": knowledge,
            "sender": sender_raw,
            "subject": subject or "(no subject)",
            "body": body[:1500],
            "greeting_name": greeting_name,
        })
    except Exception:
        reply_body = ""

    if not reply_body or len(reply_body) < 20:
        opportunity = _extract_opportunity_context(subject, body)
        if reply_type == "hiring_off_batch":
            reply_body = HIRING_OFF_BATCH_TEMPLATE.format(
                greeting_name=greeting_name,
                opportunity_context=opportunity,
                contact_name=contact["name"],
                contact_role=contact.get("role", "Team Member"),
                contact_phone=contact["phone"],
            )
        else:
            reply_body = HIRING_REPLY_TEMPLATE.format(
                greeting_name=greeting_name,
                opportunity_context=opportunity,
                contact_name=contact["name"],
                contact_role=contact.get("role", "Team Member"),
                contact_phone=contact["phone"],
            )
    else:
        reply_body = _strip_llm_signoff(reply_body)
        reply_body += "\n\n" + _get_hiring_signoff(reply_body, contact)

    # Run guardrails (NeMo output rails + legacy regex checks)
    try:
        from ocs_guardrails import check_output_rails
        guardrail_passed = check_output_rails(reply_body, rag_results, config)
        if not guardrail_passed:
            opportunity = _extract_opportunity_context(subject, body)
            if reply_type == "hiring_off_batch":
                reply_body = HIRING_OFF_BATCH_TEMPLATE.format(
                    greeting_name=greeting_name,
                    opportunity_context=opportunity,
                    contact_name=contact["name"],
                    contact_role=contact.get("role", "Team Member"),
                    contact_phone=contact["phone"],
                )
            else:
                reply_body = HIRING_REPLY_TEMPLATE.format(
                    greeting_name=greeting_name,
                    opportunity_context=opportunity,
                    contact_name=contact["name"],
                    contact_role=contact.get("role", "Team Member"),
                    contact_phone=contact["phone"],
                )
    except ImportError:
        # Fallback to legacy guardrails
        try:
            from guardrails import run_guardrails
            guardrail_result = run_guardrails(reply_body, rag_results, config)
            if not guardrail_result.passed:
                opportunity = _extract_opportunity_context(subject, body)
                if reply_type == "hiring_off_batch":
                    reply_body = HIRING_OFF_BATCH_TEMPLATE.format(
                        greeting_name=greeting_name,
                        opportunity_context=opportunity,
                        contact_name=contact["name"],
                        contact_role=contact.get("role", "Team Member"),
                        contact_phone=contact["phone"],
                    )
                else:
                    reply_body = HIRING_REPLY_TEMPLATE.format(
                        greeting_name=greeting_name,
                        opportunity_context=opportunity,
                        contact_name=contact["name"],
                        contact_role=contact.get("role", "Team Member"),
                        contact_phone=contact["phone"],
                    )
        except Exception:
            pass

    reply_body += _quote_original(sender_raw, date or "earlier", body)

    reply_subject = subject
    if not reply_subject.lower().startswith("re:"):
        reply_subject = f"Re: {subject}" if subject else "Re: Campus Recruitment at IIT Delhi"

    ref_list = list(references or [])
    if message_id and message_id not in ref_list:
        ref_list.append(message_id)

    return DraftReply(
        to=sender_email,
        subject=reply_subject,
        body=reply_body,
        cc=contact["email"],
        in_reply_to=message_id,
        references=" ".join(ref_list),
        reply_type=reply_type,
    )


def generate_hiring_reply(
    sender_raw: str,
    sender_email: str,
    subject: str,
    body: str,
    message_id: str = "",
    references: list[str] | None = None,
    date: str = "",
    *,
    config: dict | None = None,
) -> DraftReply:
    """Generate a context-aware LLM reply for on-season hiring emails."""
    if config is None:
        config = _load_config()

    return _generate_smart_hiring_reply(
        prompt_name="hiring_reply",
        sender_raw=sender_raw,
        sender_email=sender_email,
        subject=subject,
        body=body,
        message_id=message_id,
        references=references,
        date=date,
        config=config,
        reply_type="hiring",
    )


def generate_hiring_off_batch_reply(
    sender_raw: str,
    sender_email: str,
    subject: str,
    body: str,
    message_id: str = "",
    references: list[str] | None = None,
    date: str = "",
    *,
    config: dict | None = None,
) -> DraftReply:
    """Generate a context-aware LLM reply for off-batch hiring emails."""
    if config is None:
        config = _load_config()

    return _generate_smart_hiring_reply(
        prompt_name="hiring_off_batch_reply",
        sender_raw=sender_raw,
        sender_email=sender_email,
        subject=subject,
        body=body,
        message_id=message_id,
        references=references,
        date=date,
        config=config,
        reply_type="hiring_off_batch",
    )


# ─── LCEL Chain for Query Reply Generation ────────────────────────────────────

def _build_query_chain():
    """Build an LCEL chain for query reply generation."""
    prompt_text = _load_prompt("query_response")
    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm = get_llm_creative_with_retry(temperature=0.3, num_predict=512)
    parser = StrOutputParser()
    strip_tags = RunnableLambda(_strip_think_tags)

    return prompt | llm | parser | strip_tags


def generate_query_reply(
    sender_raw: str,
    sender_email: str,
    subject: str,
    body: str,
    message_id: str = "",
    references: list[str] | None = None,
    date: str = "",
    *,
    config: dict | None = None,
) -> DraftReply:
    """Generate an LLM-powered reply for query emails using hybrid RAG retrieval + LCEL chain."""
    if config is None:
        config = _load_config()

    contact = _pick_next_contact(config)

    from knowledge_base import retrieve

    query_text = f"{subject or ''} {body[:500]}"
    rag_results = retrieve(query_text, top_k=6, config=config)

    knowledge = "\n\n".join(
        f"[Source: {r['source']}]\n{r['text']}" for r in rag_results
    )

    email_body_truncated = body[:2000]
    knowledge = _trim_context(knowledge, email_body_truncated)

    few_shot = _load_prompt("few_shot_examples")

    # Run LCEL chain
    chain = _build_query_chain()

    try:
        reply_body = chain.invoke({
            "knowledge_base": knowledge,
            "few_shot_examples": few_shot,
            "sender": sender_raw,
            "subject": subject or "(no subject)",
            "body": email_body_truncated,
        })
    except Exception:
        reply_body = ""

    if not reply_body or len(reply_body) < 20:
        reply_body = (
            f"Dear {_extract_name_from_sender(sender_raw)},\n\n"
            "Thank you for reaching out to the Office of Career Services, IIT Delhi. "
            "We have received your query and will get back to you shortly."
        )

    reply_body = _strip_llm_signoff(reply_body)
    reply_body = _ensure_links(reply_body)

    # Run guardrails (NeMo output rails + legacy regex checks)
    try:
        from ocs_guardrails import check_output_rails
        guardrail_passed = check_output_rails(reply_body, rag_results, config)
        if not guardrail_passed:
            reply_body = (
                f"Dear {_extract_name_from_sender(sender_raw)},\n\n"
                "Thank you for reaching out to the Office of Career Services, IIT Delhi. "
                "We have received your query and will get back to you shortly with the relevant information."
            )
    except ImportError:
        try:
            from guardrails import run_guardrails
            guardrail_result = run_guardrails(reply_body, rag_results, config)
            if not guardrail_result.passed:
                reply_body = (
                    f"Dear {_extract_name_from_sender(sender_raw)},\n\n"
                    "Thank you for reaching out to the Office of Career Services, IIT Delhi. "
                    "We have received your query and will get back to you shortly with the relevant information."
                )
        except Exception:
            pass

    if _needs_timeline(subject or "", body):
        reply_body += "\n\n" + _TIMELINE_BLOCK

    reply_body += "\n\n" + _QUERY_SIGNOFF.format(
        contact_name=contact["name"],
        contact_role=contact.get("role", "Team Member"),
        contact_phone=contact["phone"],
    )

    reply_body += _quote_original(sender_raw, date or "earlier", body)

    reply_subject = subject
    if not reply_subject.lower().startswith("re:"):
        reply_subject = f"Re: {subject}" if subject else "Re: Your Query - OCS IIT Delhi"

    ref_list = list(references or [])
    if message_id and message_id not in ref_list:
        ref_list.append(message_id)

    return DraftReply(
        to=sender_email,
        subject=reply_subject,
        body=reply_body,
        cc=contact["email"],
        in_reply_to=message_id,
        references=" ".join(ref_list),
        reply_type="query",
    )
