"""
Generate draft replies for classified emails.

- Hiring emails: template-based reply asking recruiters to register on the portal.
- Query emails: LLM-generated response based on OCS policy knowledge base.
"""

from __future__ import annotations

import json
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
    """Pick the next team member with the fewest assignments (round-robin).

    Uses a persistent JSON file so the distribution survives restarts
    and transfers to another machine.
    """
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

_HIRING_SIGNOFF = """Registration & Resources:
Recruiter Portal: https://ocs.iitd.ac.in/portal/recruiter/auth
Registration & INF/JNF Creation Tutorial: https://owncloud.iitd.ac.in/nextcloud/index.php/s/8WAXMCBZ63zqiaP

Please let us know once the registration is completed, and we'll take this forward.

Looping in {contact_name} ({contact_role}@OCS IIT Delhi, {contact_phone}) for any further queries or assistance.

---

Warm Regards,
Office of Career Services, IIT Delhi"""


def _needs_timeline(subject: str, body: str) -> bool:
    """Check if the query is explicitly asking about timeline/dates."""
    text = f"{subject} {body}".lower()
    if "timeline" in text or "schedule" in text:
        return True
    return sum(1 for kw in _TIMELINE_KEYWORDS if kw in text) >= 2


HIRING_REPLY_TEMPLATE = """Dear {greeting_name},

Thank you for reaching out to the Office of Career Services, IIT Delhi regarding {opportunity_context}.

To move forward with circulating this opportunity through the IIT Delhi Office of Career Services, you would need to register on the IIT Delhi Recruiter Portal and create an INF (Internship Notification Form) / JNF (Job Notification Form) for the role. Once the registration and submission are completed, our team will review the listing and help take it live for students.

""" + _HIRING_SIGNOFF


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


_SKIP_FILES = {
    "OCS Brochure 2025-26 (9 October 2025).pdf",
    "PhD Brochure.pdf",
}

_PRIORITY_ORDER = [
    "OCS Timeline_2026_27_v2.pdf",
    "Recruiter_Internship_Policy_2025-26_Final.pdf",
    "Placement Policy for recruiters 2025-26_FINAL.pdf",
    "Policy for IBTO 2026-27.pdf",
    "Training Instructions.pdf",
    "AIPC_Guidelines_for recruiters 2023.pdf",
]

_MAX_DOC_CHARS = 4000
_MAX_TOTAL_CHARS = 28000


def _extract_pdf_text(path: Path) -> str:
    """Extract text from a PDF using pdfminer.six."""
    try:
        from pdfminer.high_level import extract_text
        return extract_text(str(path)).strip()
    except Exception:
        return ""


def _load_knowledge_base(config: dict) -> str:
    """Load policy documents with priority ordering for better LLM retrieval."""
    knowledge_dir = BASE_DIR / config.get("knowledge_dir", "DOC_FOR REFERENCE")
    if not knowledge_dir.exists():
        return "(No knowledge base documents found)"

    priority_files = []
    for name in _PRIORITY_ORDER:
        p = knowledge_dir / name
        if p.exists():
            priority_files.append(p)

    other_files = sorted(
        f for f in knowledge_dir.iterdir()
        if f.name not in _SKIP_FILES
        and f.name not in _PRIORITY_ORDER
        and f.suffix.lower() in (".pdf", ".md")
    )

    docs = []
    total_chars = 0
    for fpath in priority_files + other_files:
        if total_chars >= _MAX_TOTAL_CHARS:
            break

        if fpath.suffix.lower() == ".pdf":
            content = _extract_pdf_text(fpath)
        else:
            content = fpath.read_text(encoding="utf-8", errors="replace").strip()

        if not content or len(content) < 50:
            continue
        if "<!-- Start of picture text -->" in content:
            continue

        truncated = content[:_MAX_DOC_CHARS]
        docs.append(f"--- {fpath.stem} ---\n{truncated}")
        total_chars += len(truncated)

    if not docs:
        return "(No usable knowledge base documents found)"

    return "\n\n".join(docs)


def _call_ollama(prompt: str, model: str, host: str, timeout: int = 120) -> str:
    url = f"{host}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 512,
        },
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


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
    """Generate a template-based reply for genuine hiring emails."""
    if config is None:
        config = _load_config()

    contact = _pick_next_contact(config)

    greeting_name = _extract_name_from_sender(sender_raw)
    opportunity = _extract_opportunity_context(subject, body)

    reply_body = HIRING_REPLY_TEMPLATE.format(
        greeting_name=greeting_name,
        opportunity_context=opportunity,
        contact_name=contact["name"],
        contact_role=contact.get("role", "Team Member"),
        contact_phone=contact["phone"],
    )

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
        reply_type="hiring",
    )




def _strip_llm_signoff(text: str) -> str:
    """Remove any sign-off the LLM generated so we can append our standard one."""
    import re
    text = re.sub(
        r"\[.*?(?:Table|Timeline|Not included|placeholder).*?\]",
        "", text, flags=re.IGNORECASE,
    )
    lines = text.rstrip().splitlines()
    cut = len(lines)
    for i in range(len(lines) - 1, max(len(lines) - 8, -1), -1):
        low = lines[i].strip().lower()
        if any(low.startswith(s) or s in low for s in (
            "warm regards", "best regards", "regards", "thanks",
            "office of career", "contact:", "linkedin:", "+91",
            "ocs iit", "[your name]", "[your position]",
            "iit delhi", "career services",
        )):
            cut = i
        elif not low:
            continue
        else:
            break
    return "\n".join(lines[:cut]).rstrip()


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
    """Generate an LLM-powered reply for query emails using the knowledge base."""
    if config is None:
        config = _load_config()

    contact = _pick_next_contact(config)

    ollama_cfg = config.get("ollama", {})
    model = ollama_cfg.get("model", "phi3:mini")
    host = ollama_cfg.get("host", "http://localhost:11434")
    timeout = ollama_cfg.get("timeout", 120)

    from knowledge_base import retrieve

    query_text = f"{subject or ''} {body[:500]}"
    rag_results = retrieve(query_text, top_k=6, config=config)
    knowledge = "\n\n".join(
        f"[Source: {r['source']}]\n{r['text']}" for r in rag_results
    )

    prompt_template = _load_prompt("query_response")
    few_shot = _load_prompt("few_shot_examples")

    prompt = prompt_template.format(
        knowledge_base=knowledge,
        few_shot_examples=few_shot,
        sender=sender_raw,
        subject=subject or "(no subject)",
        body=body[:2000],
    )

    reply_body = _call_ollama(prompt, model, host, timeout)

    if not reply_body or len(reply_body) < 20:
        reply_body = (
            f"Dear {_extract_name_from_sender(sender_raw)},\n\n"
            "Thank you for reaching out to the Office of Career Services, IIT Delhi. "
            "We have received your query and will get back to you shortly."
        )

    reply_body = _strip_llm_signoff(reply_body)
    reply_body = _ensure_links(reply_body)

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
