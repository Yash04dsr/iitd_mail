#!/usr/bin/env python3
"""Track OCS recruiter registrations that still have no JNF/INF, then map them to IITD mail.

Typical flow:
  export OCS_BEARER_TOKEN='...'          # portal JWT (short-lived)
  python3 ocs_followup.py scan           # fetch + join + update tracker
  python3 ocs_followup.py list           # show current follow-up queue
  python3 ocs_followup.py draft          # save IITD IMAP drafts for review
  python3 ocs_followup.py send --confirm # send only after you review
"""

from __future__ import annotations

import argparse
import hashlib
import imaplib
import json
import os
import re
import smtplib
import ssl
import warnings
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
FOLLOWUP_CONFIG_PATH = BASE_DIR / "ocs_followup.yaml"
TRIAGE_CONFIG_PATH = BASE_DIR / "config.yaml"
try:
    IST = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST = timezone(timedelta(hours=5, minutes=30))

PROGRESS_STATUSES = ("in_progress", "frozen", "shortlisted")
_OCS_TOKEN: ContextVar[str | None] = ContextVar("ocs_token", default=None)
_LEGAL_SUFFIX = re.compile(
    r"\b(pvt|private|ltd|limited|llp|inc|llc|plc|company|co|india)\b",
    re.I,
)


class OcsError(Exception):
    """Recoverable OCS / mail failure for the portal (not a process exit)."""


def set_ocs_token(token: str | None) -> None:
    cleaned = (token or "").strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    _OCS_TOKEN.set(cleaned or None)


def current_ocs_token() -> str:
    token = (_OCS_TOKEN.get() or os.environ.get("OCS_BEARER_TOKEN", "")).strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token:
        raise OcsError("OCS token is not set. A coordinator must paste a fresh portal JWT.")
    return token


def normalize_company(name: str | None) -> str:
    text = (name or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = _LEGAL_SUFFIX.sub(" ", text)
    return " ".join(text.split())


@dataclass
class RecruiterRow:
    email: str
    name: str
    company_name: str
    activated: bool
    registration: str | None
    registration_ist: str | None
    days_ago: int | None


@dataclass
class JdRow:
    email: str
    company_name: str
    profile_code: int | None
    status: str
    frozen: bool
    in_progress: bool
    selected_count: int


@dataclass
class FollowupTarget:
    email: str
    name: str
    company_name: str
    activated: bool
    registration: str | None
    registration_ist: str | None
    days_ago: int | None
    jd_count: int
    jd_statuses: list[str]
    reason: str
    company_key: str = ""
    mail_status: str = "pending"
    mailed_at: str | None = None


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def load_followup_config() -> dict[str, Any]:
    return _load_yaml(FOLLOWUP_CONFIG_PATH)


def load_triage_config() -> dict[str, Any]:
    if TRIAGE_CONFIG_PATH.exists():
        return _load_yaml(TRIAGE_CONFIG_PATH)
    return {}


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {current_ocs_token()}", "Accept": "application/json"}


_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


def _ssl_verify() -> bool:
    return os.environ.get("OCS_SSL_VERIFY", "0").strip().lower() not in {"0", "false", "no"}


def _ocs_session() -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    verify = _ssl_verify()
    sess.verify = verify
    if not verify:
        warnings.filterwarnings("ignore", message="Unverified HTTPS request")
    return sess


def _as_jwt(payload: Any) -> str | None:
    if payload is None:
        return None
    if isinstance(payload, str):
        token = payload.strip().strip('"')
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if token.count(".") >= 2 and token.startswith("eyJ"):
            return token
        found = _JWT_RE.search(token)
        return found.group(0) if found else None
    if isinstance(payload, dict):
        for key in ("token", "access_token", "jwt", "authorization", "data", "result", "payload", "message"):
            if payload.get(key):
                got = _as_jwt(payload[key])
                if got:
                    return got
        for value in payload.values():
            got = _as_jwt(value)
            if got:
                return got
    if isinstance(payload, (list, tuple)):
        for item in payload:
            got = _as_jwt(item)
            if got:
                return got
    return None


def _token_from_response(resp: requests.Response) -> str | None:
    try:
        payload = resp.json()
    except ValueError:
        payload = resp.text
    token = _as_jwt(payload) or _as_jwt(resp.text)
    if token:
        return token
    for header in ("Authorization", "X-Auth-Token", "X-Access-Token"):
        token = _as_jwt(resp.headers.get(header, ""))
        if token:
            return token
    return None


def login_admin(username: str, password: str, cfg: dict[str, Any] | None = None) -> str:
    """Exchange coordinator/admin portal credentials for a short-lived JWT.

    Students need a captcha; admin/coordinator login does not.
    A successful call returns the JWT as the response body.
    """
    cfg = cfg or load_followup_config()
    base = cfg["ocs"]["base_url"].rstrip("/")
    digest = hashlib.md5(password.encode("utf-8")).hexdigest()
    body = {"username": username.strip(), "password": digest}
    sess = _ocs_session()
    last_reject = None
    try:
        for path in ("/admin/login", "/coordi/login"):
            resp = sess.post(
                base + path,
                json=body,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=45,
            )
            token = _token_from_response(resp)
            if token:
                return token
            if resp.status_code == 401:
                last_reject = "OCS rejected that username or password."
                continue
            if resp.status_code >= 400:
                last_reject = f"OCS login failed ({resp.status_code})."
    except requests.exceptions.SSLError as exc:
        raise OcsError("Could not reach OCS (TLS).") from exc
    except requests.exceptions.RequestException as exc:
        raise OcsError("Could not reach OCS. Check campus network.") from exc
    raise OcsError(last_reject or "OCS accepted the login but no token came back.")


def fetch_json(url: str, params: dict[str, Any] | None = None) -> Any:
    try:
        resp = _ocs_session().get(
            url,
            headers=_auth_headers(),
            params=params,
            timeout=120,
        )
    except requests.exceptions.SSLError as exc:
        raise OcsError("Could not reach OCS (TLS).") from exc
    except requests.exceptions.RequestException as exc:
        raise OcsError("Could not reach OCS. Check campus network.") from exc
    if resp.status_code == 401:
        raise OcsError("OCS session expired. Connect OCS again.")
    resp.raise_for_status()
    return resp.json()


def registration_ist_date(value: str | None) -> date | None:
    if not value:
        return None
    raw = value.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(IST).date()


def days_since(reg_date: date | None, today: date) -> int | None:
    if reg_date is None:
        return None
    return (today - reg_date).days


def derive_jd_status(profile: dict[str, Any]) -> str:
    if (profile.get("selected_count") or 0) > 0:
        return "shortlisted"
    if profile.get("frozen") is True:
        return "frozen"
    if profile.get("in_progress") is True:
        return "in_progress"
    if profile.get("approved") is True:
        return "approved"
    return "initiated"


def normalize_email(value: str | None) -> str:
    return (value or "").strip().lower()


def fetch_recruiters(cfg: dict[str, Any]) -> list[RecruiterRow]:
    ocs = cfg["ocs"]
    url = ocs["base_url"].rstrip("/") + ocs["recruiters_path"]
    today = datetime.now(IST).date()
    rows: list[RecruiterRow] = []
    for item in fetch_json(url):
        email = normalize_email(item.get("email"))
        if not email:
            continue
        reg = item.get("registration")
        ist = registration_ist_date(reg)
        rows.append(
            RecruiterRow(
                email=email,
                name=(item.get("name") or "").strip(),
                company_name=(item.get("company_name") or "").strip(),
                activated=bool(item.get("activated")),
                registration=reg,
                registration_ist=ist.isoformat() if ist else None,
                days_ago=days_since(ist, today),
            )
        )
    return rows


def fetch_jds(cfg: dict[str, Any]) -> list[JdRow]:
    ocs = cfg["ocs"]
    url = ocs["base_url"].rstrip("/") + ocs["profiles_path"]
    payload = fetch_json(
        url,
        params={"code": ocs["session_code"], "archived": str(ocs.get("archived", False)).lower()},
    )
    rows: list[JdRow] = []
    for item in payload:
        email = normalize_email(item.get("email"))
        if not email:
            continue
        rows.append(
            JdRow(
                email=email,
                company_name=(item.get("company_name") or "").strip(),
                profile_code=item.get("profile_code"),
                status=derive_jd_status(item),
                frozen=bool(item.get("frozen")),
                in_progress=bool(item.get("in_progress")),
                selected_count=int(item.get("selected_count") or 0),
            )
        )
    return rows


def jds_by_email(jds: list[JdRow]) -> dict[str, list[JdRow]]:
    grouped: dict[str, list[JdRow]] = {}
    for jd in jds:
        grouped.setdefault(jd.email, []).append(jd)
    return grouped


def is_progressed(jds: list[JdRow]) -> bool:
    return any(
        jd.status in PROGRESS_STATUSES or jd.frozen or jd.in_progress or jd.selected_count > 0
        for jd in jds
    )


def idle_days(cfg: dict[str, Any]) -> int:
    window = cfg.get("window") or {}
    return int(window.get("idle_days") or window.get("min_days_ago") or 3)


def monday_extra_days(cfg: dict[str, Any]) -> set[int]:
    window = cfg.get("window") or {}
    extra = window.get("monday_extra_days")
    if extra is None:
        return {4, 5}
    return {int(x) for x in extra}


def scan_days(cfg: dict[str, Any]) -> set[int]:
    days = {idle_days(cfg)}
    days.update(monday_extra_days(cfg))
    return days


def auto_send_days(cfg: dict[str, Any], today: date | None = None) -> set[int]:
    """Days-ago values the 10:00 IST job may send. Empty on Saturday/Sunday."""
    today = today or datetime.now(IST).date()
    weekday = today.weekday()
    if weekday >= 5:
        return set()
    days = {idle_days(cfg)}
    if weekday == 0:
        days.update(monday_extra_days(cfg))
    return days


def find_targets(
    recruiters: list[RecruiterRow],
    jds: list[JdRow],
    cfg: dict[str, Any],
    *,
    days_ago: set[int] | None = None,
) -> list[FollowupTarget]:
    allowed = days_ago if days_ago is not None else scan_days(cfg)
    include_initiated = bool(cfg.get("match", {}).get("include_initiated_only", False))
    by_email = jds_by_email(jds)

    targets: list[FollowupTarget] = []
    for rec in recruiters:
        if rec.days_ago is None or rec.days_ago not in allowed:
            continue
        found = by_email.get(rec.email, [])
        if not found:
            reason = "no_jnf"
        elif is_progressed(found):
            continue
        elif include_initiated:
            reason = "initiated_only"
        else:
            continue
        targets.append(
            FollowupTarget(
                email=rec.email,
                name=rec.name,
                company_name=rec.company_name,
                activated=rec.activated,
                registration=rec.registration,
                registration_ist=rec.registration_ist,
                days_ago=rec.days_ago,
                jd_count=len(found),
                jd_statuses=sorted({jd.status for jd in found}),
                reason=reason,
                company_key=normalize_company(rec.company_name),
            )
        )
    targets.sort(key=lambda t: (t.registration_ist or "", t.company_name.lower()))
    return targets


def tracker_path(cfg: dict[str, Any]) -> Path:
    return BASE_DIR / cfg["mail"]["tracker_file"]


def load_tracker(cfg: dict[str, Any]) -> dict[str, Any]:
    path = tracker_path(cfg)
    if not path.exists():
        return {"targets": {}, "updated_at": None}
    return json.loads(path.read_text(encoding="utf-8"))


def save_tracker(cfg: dict[str, Any], data: dict[str, Any]) -> None:
    path = tracker_path(cfg)
    data["updated_at"] = datetime.now(IST).isoformat()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_tracker(cfg: dict[str, Any], targets: list[FollowupTarget]) -> list[FollowupTarget]:
    store = load_tracker(cfg)
    existing: dict[str, Any] = store.get("targets", {})
    now = datetime.now(IST).isoformat()
    seen = set()

    for target in targets:
        seen.add(target.email)
        prev = existing.get(target.email, {})
        target.mail_status = prev.get("mail_status", "pending")
        target.mailed_at = prev.get("mailed_at")
        existing[target.email] = {
            **asdict(target),
            "first_seen": prev.get("first_seen", now),
            "last_seen": now,
        }

    for email, prev in existing.items():
        if email in seen:
            continue
        if prev.get("reason") in {"no_jnf", "initiated_only"} and prev.get("mail_status") != "resolved":
            prev["resolved_at"] = now
            prev["reason"] = "resolved_has_jnf_or_left_window"
            prev["mail_status"] = prev.get("mail_status", "pending")

    store["targets"] = existing
    save_tracker(cfg, store)
    return targets


def current_queue(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    store = load_tracker(cfg)
    today = datetime.now(IST).date()
    allowed = scan_days(cfg)
    rows = []
    for item in store.get("targets", {}).values():
        if item.get("reason") not in {"no_jnf", "initiated_only"}:
            continue
        if item.get("mail_status") in {"sent", "resolved"}:
            continue
        ist = item.get("registration_ist")
        try:
            ago = days_since(date.fromisoformat(ist), today) if ist else item.get("days_ago")
        except ValueError:
            ago = item.get("days_ago")
        if ago not in allowed:
            continue
        item = dict(item)
        item["days_ago"] = ago
        if not item.get("company_key"):
            item["company_key"] = normalize_company(item.get("company_name"))
        rows.append(item)
    rows.sort(key=lambda x: (x.get("registration_ist") or "", x.get("company_name") or ""))
    return rows


def _pick_loop_contact(triage: dict[str, Any], *, rotate: bool) -> dict[str, str]:
    if rotate:
        try:
            from draft_reply import _pick_next_contact

            return _pick_next_contact(triage)
        except Exception:
            pass
    team = triage.get("team", {})
    for member in team.get("overall_coordinator", []):
        if "yash" in (member.get("name") or "").lower():
            return member
    oc = (team.get("overall_coordinator") or [{}])[0]
    return {
        "name": oc.get("name", "OCS Team"),
        "email": oc.get("email", "ocs@iitd.ac.in"),
        "phone": oc.get("phone", ""),
    }


def _first_name(value: str | None) -> str:
    name = (value or "").strip()
    return name.split()[0] if name else "Team"


def format_loop_line(people: list[dict[str, str]]) -> str:
    names: list[str] = []
    seen: set[str] = set()
    for person in people:
        name = (person.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        names.append(name)
    if not names:
        return "the Manage Recruiter team at OCS IIT Delhi"
    if len(names) == 1:
        return f"{names[0]} from the Manage Recruiter team at OCS IIT Delhi"
    return f"{', '.join(names[:-1])} and {names[-1]} from the Manage Recruiter team at OCS IIT Delhi"


def _phone_display(value: str | None) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    if raw.startswith("+") or raw.startswith("("):
        return raw
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) == 10:
        return f"+91 {digits}"
    if len(digits) == 12 and digits.startswith("91"):
        return f"+{digits}"
    return raw


def build_email_body(
    target: dict[str, Any],
    cfg: dict[str, Any],
    contact: dict[str, str] | None = None,
    *,
    signer: dict[str, str] | None = None,
    loop_people: list[dict[str, str]] | None = None,
) -> str:
    links = cfg["links"]
    signer = signer or contact or {}
    recruiter = (target.get("name") or "").strip() or "Sir/Madam"
    company = target.get("company_name") or "your organisation"
    position = (signer.get("position") or signer.get("title") or "Central Team Member").strip()
    poc_name = (signer.get("name") or "").strip()
    phone = _phone_display(signer.get("phone"))
    named = bool(poc_name) and poc_name.lower() not in {"manage recruiter team", "ocs team"}
    if named:
        cc_bits = "CC'd on this email"
        if phone:
            cc_bits = f"{cc_bits}, {phone}"
        poc_line = (
            f"If you are already in touch with someone regarding this process, kindly let us know. "
            f"Otherwise, please feel free to reach out to our {position}, {poc_name} "
            f"({cc_bits}), for any queries or concerns, and they will guide you through the next steps."
        )
    else:
        poc_line = (
            "If you are already in touch with someone regarding this process, kindly let us know. "
            "Otherwise, please reply on this thread and we will connect you with your Point of Contact."
        )
    return f"""Dear {recruiter},

Greetings from the Office of Career Services, IIT Delhi.

We noticed that you have registered on the OCS portal but have not yet created a Job Notification Form (JNF) / Internship Notification Form (INF). Completing and freezing this form is essential to finalise your interest in hiring at IIT Delhi and to proceed with the subsequent steps of the hiring process, i.e., Applications, Tests, Pre-Placement Talks (PPTs), and Interviews.

{poc_line} We would be delighted to have {company} on board for campus Internships/Placements at IIT Delhi.

For your convenience, you may also refer to the following tutorial on using the recruiter portal:

Recruiter portal: {links['portal']}
Recruiter portal tutorial: {links['tutorial']}

We look forward to your response :)

--
सादर,
Regards,

करियर सेवाएँ कार्यालय
भारतीय प्रौद्योगिकी संस्थान दिल्ली

Office of Career Services
Indian Institute of Technology Delhi
"""


def _from_address(triage: dict[str, Any]) -> str:
    login = os.environ.get("IITD_LOGIN", "")
    return triage.get("from_address") or (f"{login}@iitd.ac.in" if login else "")


def _build_mime(
    *,
    to_addr: str,
    subject: str,
    body: str,
    from_addr: str,
    cc: str,
) -> MIMEText:
    msg = MIMEText(body, "plain", "utf-8")
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="iitd.ac.in")
    if cc:
        msg["Cc"] = cc
    return msg


ALWAYS_CC = ("placement@iitd.ac.in",)


def _cc_list(
    cfg: dict[str, Any],
    contact: dict[str, str] | None = None,
    from_addr: str = "",
) -> str:
    contact = contact or {}
    from_l = (from_addr or "").strip().lower()
    parts: list[str] = []
    extra = (cfg["mail"].get("extra_cc") or "").strip()
    if extra:
        parts.extend(p.strip() for p in extra.split(",") if p.strip())
    for item in ALWAYS_CC:
        if item.lower() != from_l:
            parts.append(item)
    email = (contact.get("email") or "").strip()
    if email and email.lower() != from_l:
        parts.append(email)
    seen: list[str] = []
    for item in parts:
        lowered = item.lower()
        if not item or lowered == from_l or lowered in {s.lower() for s in seen}:
            continue
        seen.append(item)
    return ", ".join(seen)


def _imap_login():
    login = os.environ.get("IITD_LOGIN", "")
    password = os.environ.get("IITD_PASSWORD", "")
    if not login or not password:
        raise SystemExit("IITD_LOGIN / IITD_PASSWORD are not set. Use the same .env as the mail triage scripts.")
    host = os.environ.get("IITD_IMAP_HOST", "mailstore.iitd.ac.in")
    port = int(os.environ.get("IITD_IMAP_PORT", "993"))
    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=60)
    client.login(login, password)
    return client


def save_imap_draft(msg: MIMEText, folder: str) -> None:
    client = _imap_login()
    try:
        try:
            client.select(folder)
            client.close()
        except imaplib.IMAP4.error:
            client.create(folder)
        now = imaplib.Time2Internaldate(datetime.now(timezone.utc))
        status, _ = client.append(folder, "\\Draft", now, msg.as_bytes())
        if status != "OK":
            raise RuntimeError(f"IMAP APPEND failed: {status}")
    finally:
        try:
            client.logout()
        except Exception:
            pass


def send_smtp(
    msg: MIMEText,
    recipients: list[str],
    cfg: dict[str, Any],
    triage: dict[str, Any],
    *,
    login: str | None = None,
    password: str | None = None,
    from_addr: str | None = None,
) -> None:
    login = login or os.environ.get("IITD_LOGIN", "")
    password = password or os.environ.get("IITD_PASSWORD", "")
    if not login or not password:
        raise OcsError("IITD webmail login and password are required for this send.")
    smtp_cfg = cfg.get("smtp", {})
    host = smtp_cfg.get("host") or triage.get("smtp", {}).get("host", "smtp.iitd.ac.in")
    port = int(smtp_cfg.get("port") or 465)
    from_addr = from_addr or _from_address(triage) or f"{login}@iitd.ac.in"
    ctx = ssl.create_default_context()
    try:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=60) as server:
            server.login(login, password)
            server.send_message(msg, from_addr=from_addr, to_addrs=recipients)
    except smtplib.SMTPAuthenticationError as exc:
        raise OcsError("IITD SMTP rejected the login. Check the Kerberos id and password.") from exc
    except smtplib.SMTPException as exc:
        raise OcsError(f"SMTP send failed: {exc}") from exc


def mark_mail_status(cfg: dict[str, Any], email: str, status: str) -> None:
    store = load_tracker(cfg)
    row = store.setdefault("targets", {}).get(email)
    if not row:
        return
    row["mail_status"] = status
    row["mailed_at"] = datetime.now(IST).isoformat()
    save_tracker(cfg, store)


def print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No follow-up targets in this window.")
        return
    print(f"{'Reg (IST)':<12} {'Days':<5} {'Mail':<10} {'Company':<42} {'Contact':<22} {'Email'}")
    print("-" * 130)
    for row in rows:
        print(
            f"{row.get('registration_ist') or '-':<12} "
            f"{str(row.get('days_ago') if row.get('days_ago') is not None else '-'):<5} "
            f"{row.get('mail_status', 'pending'):<10} "
            f"{(row.get('company_name') or '')[:41]:<42} "
            f"{(row.get('name') or '')[:21]:<22} "
            f"{row.get('email')}"
        )
    print(f"\n{len(rows)} recruiter(s).")


def cmd_scan(cfg: dict[str, Any]) -> None:
    print("Fetching manage-recruiters and P2027 profiles…")
    recruiters = fetch_recruiters(cfg)
    jds = fetch_jds(cfg)
    targets = find_targets(recruiters, jds, cfg)
    merge_tracker(cfg, targets)
    print(
        f"Recruiters: {len(recruiters)}  |  {cfg['ocs']['session_code']} JNFs: {len(jds)}  |  "
        f"new window targets: {len(targets)}"
    )
    print_table([asdict(t) for t in targets])
    print(f"\nTracker saved to {tracker_path(cfg)}")


def cmd_list(cfg: dict[str, Any]) -> None:
    print_table(current_queue(cfg))


def _mail_jobs(
    cfg: dict[str, Any],
    only_pending: bool,
    *,
    rotate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], str, dict[str, Any]]:
    triage = load_triage_config()
    contact = _pick_loop_contact(triage, rotate=rotate)
    subject = cfg["mail"]["subject"]
    rows = current_queue(cfg)
    if only_pending:
        rows = [r for r in rows if r.get("mail_status") == "pending"]
    return rows, contact, subject, triage


def cmd_draft(cfg: dict[str, Any]) -> None:
    rows, contact, subject, triage = _mail_jobs(cfg, only_pending=True, rotate=True)
    if not rows:
        print("Nothing pending to draft.")
        return
    from_addr = _from_address(triage)
    if not from_addr:
        raise SystemExit("No from_address. Set from_address in config.yaml or IITD_LOGIN.")
    folder = cfg["mail"].get("drafts_folder", "Drafts")
    cc = _cc_list(cfg, contact, from_addr=from_addr)
    for row in rows:
        body = build_email_body(row, cfg, contact)
        msg = _build_mime(to_addr=row["email"], subject=subject, body=body, from_addr=from_addr, cc=cc)
        save_imap_draft(msg, folder)
        mark_mail_status(cfg, row["email"], "drafted")
        print(f"Drafted → {row['email']} ({row['company_name']})")
    print(f"\n{len(rows)} draft(s) saved in IMAP folder {folder!r}. Review them in webmail before sending.")


def cmd_send(cfg: dict[str, Any], confirm: bool) -> None:
    if not confirm:
        raise SystemExit("Refusing to send without --confirm. Review drafts first, then rerun with --confirm.")
    rows, contact, subject, triage = _mail_jobs(cfg, only_pending=False, rotate=True)
    rows = [r for r in rows if r.get("mail_status") in {"pending", "drafted"}]
    if not rows:
        print("Nothing to send.")
        return
    from_addr = _from_address(triage)
    cc = _cc_list(cfg, contact, from_addr=from_addr)
    extra_recipients = [p.strip() for p in cc.split(",") if p.strip()]
    for row in rows:
        body = build_email_body(row, cfg, contact)
        msg = _build_mime(to_addr=row["email"], subject=subject, body=body, from_addr=from_addr, cc=cc)
        send_smtp(msg, [row["email"], *extra_recipients], cfg, triage)
        mark_mail_status(cfg, row["email"], "sent")
        print(f"Sent → {row['email']} ({row['company_name']})")
    print(f"\n{len(rows)} mail(s) sent via IITD SMTP.")


def preview_one(cfg: dict[str, Any]) -> None:
    rows, contact, subject, triage = _mail_jobs(cfg, only_pending=False)
    if not rows:
        print("No targets to preview. Run scan first.")
        return
    row = rows[0]
    from_addr = _from_address(triage)
    print(f"To: {row['email']}")
    print(f"From: {from_addr}")
    print(f"Subject: {subject}")
    print(f"Cc: {_cc_list(cfg, contact, from_addr=from_addr)}")
    print()
    print(build_email_body(row, cfg, contact))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCS registration follow-up → IITD mail")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="Fetch both OCS APIs and refresh the follow-up tracker")
    sub.add_parser("list", help="Show recruiters still waiting for a JNF/INF nudge")
    sub.add_parser("preview", help="Print one sample mail body")
    sub.add_parser("draft", help="Save IMAP drafts (does not send)")
    send = sub.add_parser("send", help="Send follow-up mails via IITD SMTP")
    send.add_argument("--confirm", action="store_true", help="Required. Actually send.")
    return parser


def main() -> None:
    cfg = load_followup_config()
    args = build_parser().parse_args()
    try:
        if args.command == "scan":
            cmd_scan(cfg)
        elif args.command == "list":
            cmd_list(cfg)
        elif args.command == "preview":
            preview_one(cfg)
        elif args.command == "draft":
            cmd_draft(cfg)
        elif args.command == "send":
            cmd_send(cfg, confirm=args.confirm)
    except OcsError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
