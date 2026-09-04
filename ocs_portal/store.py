"""Postgres state for portal users, company relationships, and the send ledger.

IITD, OCS, and desk mailbox passwords are never written here.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    IST = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST = timezone(timedelta(hours=5, minutes=30))

STATE_PATH = Path(__file__).resolve().parent.parent / "ocs_portal_state.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
_LOCK = threading.Lock()
_MIGRATED = False

RELATIONSHIPS = ("standard", "partner", "strategic", "do_not_nudge")
COMPANY_STATUSES = (
    ("not_started", "Not started"),
    ("mailed", "Mail sent"),
    ("talked", "Spoke with company"),
    ("has_poc", "They already have a PoC"),
    ("we_are_poc", "We are the PoC"),
    ("form_created", "INF/JNF created"),
    ("frozen", "Form frozen"),
    ("not_hiring", "Not hiring / dropped"),
)
COMPANY_STATUS_LABELS = dict(COMPANY_STATUSES)
DESK_ROLES = ("ctm", "exe")

DEFAULT_DATABASE_URL = "postgresql://ocs:ocs@127.0.0.1:5433/ocs_portal"


def _now() -> str:
    return datetime.now(IST).isoformat()


def database_url() -> str:
    return (os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()


def empty_state() -> dict[str, Any]:
    return {
        "users": {},
        "companies": {},
        "ledger": [],
        "audit": [],
        "assignments": {},
        "invites": {},
        "mailbox": {},
        "ocs_login": {},
        "rr_index": 0,
        "daily": {},
    }


def _connect():
    import psycopg

    return psycopg.connect(database_url())


def migrate() -> None:
    global _MIGRATED
    if _MIGRATED:
        return
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with _LOCK:
        if _MIGRATED:
            return
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()
        _MIGRATED = True
        import_json_if_present()


def strip_persisted_secrets(state: dict[str, Any]) -> bool:
    """Drop any leftover password blobs. Usernames and portal hashes stay."""
    changed = False
    box = state.get("mailbox")
    if isinstance(box, dict) and box.get("smtp_blob") is not None:
        box.pop("smtp_blob", None)
        changed = True
    ocs = state.get("ocs_login")
    if isinstance(ocs, dict) and ocs.get("blob") is not None:
        ocs.pop("blob", None)
        changed = True
    for user in (state.get("users") or {}).values():
        if not isinstance(user, dict):
            continue
        for key in ("iitd_wrap", "ocs_wrap"):
            if key in user:
                user.pop(key, None)
                changed = True
    return changed


def scrub_persisted_secrets() -> bool:
    migrate()
    with _LOCK:
        state = _load_state_unlocked()
        if not strip_persisted_secrets(state):
            return False
        _save_state_unlocked(state)
        return True


def _row_user(row) -> dict[str, Any]:
    return {
        "name": row[1] or "",
        "email": row[0],
        "role": row[2] or "ctm",
        "title": row[3] or "",
        "iitd_login": row[4] or "",
        "ocs_username": row[5] or "",
        "phone": row[6] or "",
        "linkedin": row[7] or "",
        "password_hash": row[8],
        "onboarded": bool(row[9]),
        "active": bool(row[10]),
    }


def _load_state_unlocked() -> dict[str, Any]:
    state = empty_state()
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT email, name, role, title, iitd_login, ocs_username, phone, linkedin,
                       password_hash, onboarded, active
                FROM users
                """
            )
            for row in cur.fetchall():
                user = _row_user(row)
                state["users"][user["email"]] = user

            cur.execute(
                """
                SELECT company_key, display, relationship, note, do_not_nudge, preferred_email,
                       outreach_status, outreach_remarks, outreach_by, outreach_by_name, outreach_at
                FROM companies
                """
            )
            for row in cur.fetchall():
                state["companies"][row[0]] = {
                    "display": row[1] or "",
                    "relationship": row[2] or "standard",
                    "note": row[3] or "",
                    "do_not_nudge": bool(row[4]),
                    "preferred_email": row[5] or "",
                    "outreach_status": row[6] or "not_started",
                    "outreach_remarks": row[7] or "",
                    "outreach_by": row[8] or "",
                    "outreach_by_name": row[9] or "",
                    "outreach_at": row[10] or "",
                }

            cur.execute(
                "SELECT recruiter_email, ctm, assigned_at, assigned_by, company_key FROM assignments"
            )
            for row in cur.fetchall():
                state["assignments"][row[0]] = {
                    "ctm": row[1] or "",
                    "at": row[2] or "",
                    "by": row[3] or "",
                    "company_key": row[4] or "",
                }

            cur.execute("SELECT token, email, role FROM invites")
            for row in cur.fetchall():
                state["invites"][row[0]] = {"email": row[1], "role": row[2] or "ctm"}

            cur.execute(
                """
                SELECT email, company_key, company_name, sent_at, sent_by, sent_by_name, status, from_addr
                FROM ledger
                ORDER BY id
                """
            )
            for row in cur.fetchall():
                state["ledger"].append(
                    {
                        "email": row[0] or "",
                        "company_key": row[1] or "",
                        "company_name": row[2] or "",
                        "sent_at": row[3] or "",
                        "sent_by": row[4] or "",
                        "sent_by_name": row[5] or "",
                        "status": row[6] or "",
                        "from_addr": row[7] or "",
                    }
                )

            cur.execute("SELECT at, actor, action, detail FROM audit ORDER BY id")
            for row in cur.fetchall():
                state["audit"].append(
                    {
                        "at": row[0] or "",
                        "actor": row[1] or "",
                        "action": row[2] or "",
                        "detail": row[3] or "",
                    }
                )

            cur.execute(
                "SELECT from_address, smtp_login, linked_by, linked_at FROM mailbox WHERE id = 1"
            )
            box = cur.fetchone()
            if box and any(box):
                state["mailbox"] = {
                    "from_address": box[0] or "",
                    "smtp_login": box[1] or "",
                    "linked_by": box[2] or "",
                    "linked_at": box[3] or "",
                }

            cur.execute(
                "SELECT username, linked_by, linked_at FROM ocs_settings WHERE id = 1"
            )
            ocs = cur.fetchone()
            if ocs and any(ocs):
                state["ocs_login"] = {
                    "username": ocs[0] or "",
                    "linked_by": ocs[1] or "",
                    "linked_at": ocs[2] or "",
                }

            cur.execute("SELECT key, value FROM app_meta")
            for key, value in cur.fetchall():
                if key == "rr_index":
                    try:
                        state["rr_index"] = int(value)
                    except (TypeError, ValueError):
                        state["rr_index"] = 0
                elif key == "daily":
                    state["daily"] = value if isinstance(value, dict) else {}
        conn.commit()
    return state


def _save_state_unlocked(data: dict[str, Any]) -> None:
    strip_persisted_secrets(data)
    users = data.get("users") or {}
    companies = data.get("companies") or {}
    assignments = data.get("assignments") or {}
    invites = data.get("invites") or {}
    ledger = data.get("ledger") or []
    audit_rows = data.get("audit") or []
    mailbox = data.get("mailbox") or {}
    ocs_login = data.get("ocs_login") or {}
    rr_index = int(data.get("rr_index") or 0)
    daily = data.get("daily") or {}

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users")
            for email, user in users.items():
                email = (email or "").strip().lower()
                if not email:
                    continue
                cur.execute(
                    """
                    INSERT INTO users (
                        email, name, role, title, iitd_login, ocs_username, phone, linkedin,
                        password_hash, onboarded, active
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        email,
                        user.get("name") or "",
                        user.get("role") or "ctm",
                        user.get("title") or "",
                        user.get("iitd_login") or "",
                        user.get("ocs_username") or "",
                        user.get("phone") or "",
                        user.get("linkedin") or "",
                        user.get("password_hash"),
                        bool(user.get("onboarded") or user.get("password_hash")),
                        bool(user.get("active", True)),
                    ),
                )

            cur.execute("DELETE FROM companies")
            for key, rec in companies.items():
                if not key:
                    continue
                cur.execute(
                    """
                    INSERT INTO companies (
                        company_key, display, relationship, note, do_not_nudge, preferred_email,
                        outreach_status, outreach_remarks, outreach_by, outreach_by_name, outreach_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        key,
                        rec.get("display") or "",
                        rec.get("relationship") or "standard",
                        rec.get("note") or "",
                        bool(rec.get("do_not_nudge") or rec.get("relationship") == "do_not_nudge"),
                        rec.get("preferred_email") or "",
                        rec.get("outreach_status") or "not_started",
                        rec.get("outreach_remarks") or "",
                        rec.get("outreach_by") or "",
                        rec.get("outreach_by_name") or "",
                        rec.get("outreach_at") or "",
                    ),
                )

            cur.execute("DELETE FROM assignments")
            for email, asg in assignments.items():
                email = (email or "").strip().lower()
                if not email:
                    continue
                cur.execute(
                    """
                    INSERT INTO assignments (recruiter_email, ctm, assigned_at, assigned_by, company_key)
                    VALUES (%s,%s,%s,%s,%s)
                    """,
                    (
                        email,
                        (asg.get("ctm") or "").strip().lower(),
                        asg.get("at") or "",
                        asg.get("by") or "",
                        asg.get("company_key") or "",
                    ),
                )

            cur.execute("DELETE FROM invites")
            for token, invite in invites.items():
                if not token:
                    continue
                cur.execute(
                    "INSERT INTO invites (token, email, role) VALUES (%s,%s,%s)",
                    (token, (invite.get("email") or "").strip().lower(), invite.get("role") or "ctm"),
                )

            cur.execute("DELETE FROM ledger")
            for row in ledger:
                cur.execute(
                    """
                    INSERT INTO ledger (
                        email, company_key, company_name, sent_at, sent_by, sent_by_name, status, from_addr
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        row.get("email") or "",
                        row.get("company_key") or "",
                        row.get("company_name") or "",
                        row.get("sent_at") or "",
                        row.get("sent_by") or "",
                        row.get("sent_by_name") or "",
                        row.get("status") or "",
                        row.get("from_addr") or "",
                    ),
                )

            cur.execute("DELETE FROM audit")
            for row in audit_rows[-400:]:
                cur.execute(
                    "INSERT INTO audit (at, actor, action, detail) VALUES (%s,%s,%s,%s)",
                    (
                        row.get("at") or "",
                        row.get("actor") or "",
                        row.get("action") or "",
                        (row.get("detail") or "")[:400],
                    ),
                )

            cur.execute(
                """
                INSERT INTO mailbox (id, from_address, smtp_login, linked_by, linked_at)
                VALUES (1,%s,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET
                    from_address = EXCLUDED.from_address,
                    smtp_login = EXCLUDED.smtp_login,
                    linked_by = EXCLUDED.linked_by,
                    linked_at = EXCLUDED.linked_at
                """,
                (
                    mailbox.get("from_address") or "",
                    mailbox.get("smtp_login") or "",
                    mailbox.get("linked_by") or "",
                    mailbox.get("linked_at") or "",
                ),
            )

            cur.execute(
                """
                INSERT INTO ocs_settings (id, username, linked_by, linked_at)
                VALUES (1,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET
                    username = EXCLUDED.username,
                    linked_by = EXCLUDED.linked_by,
                    linked_at = EXCLUDED.linked_at
                """,
                (
                    ocs_login.get("username") or "",
                    ocs_login.get("linked_by") or "",
                    ocs_login.get("linked_at") or "",
                ),
            )

            cur.execute(
                """
                INSERT INTO app_meta (key, value) VALUES ('rr_index', %s::jsonb)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                (json.dumps(rr_index),),
            )
            cur.execute(
                """
                INSERT INTO app_meta (key, value) VALUES ('daily', %s::jsonb)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                (json.dumps(daily),),
            )
        conn.commit()


def load_state() -> dict[str, Any]:
    migrate()
    with _LOCK:
        return _load_state_unlocked()


def save_state(data: dict[str, Any]) -> None:
    migrate()
    with _LOCK:
        _save_state_unlocked(data)


def mutate(fn):
    migrate()
    with _LOCK:
        state = _load_state_unlocked()
        result = fn(state)
        strip_persisted_secrets(state)
        _save_state_unlocked(state)
        return result


def import_json_if_present() -> bool:
    """One-shot import from ocs_portal_state.json when the users table is empty."""
    if not STATE_PATH.exists():
        return False
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM users")
            count = cur.fetchone()[0]
        conn.commit()
    if count:
        return False
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    state = empty_state()
    state.update({k: data.get(k, state[k]) for k in state})
    state.setdefault("users", {})
    state.setdefault("companies", {})
    state.setdefault("ledger", [])
    state.setdefault("audit", [])
    state.setdefault("assignments", {})
    state.setdefault("invites", {})
    state.setdefault("mailbox", {})
    state.setdefault("ocs_login", {})
    state.setdefault("rr_index", 0)
    state.setdefault("daily", {})
    strip_persisted_secrets(state)
    _save_state_unlocked(state)
    bak = STATE_PATH.with_suffix(".json.imported.bak")
    try:
        STATE_PATH.replace(bak)
    except OSError:
        pass
    return True


def audit(state: dict[str, Any], actor: str, action: str, detail: str) -> None:
    state["audit"].append(
        {"at": _now(), "actor": actor, "action": action, "detail": detail[:400]}
    )
    state["audit"] = state["audit"][-400:]


def has_admin(state: dict[str, Any] | None = None) -> bool:
    data = state if state is not None else load_state()
    return any(u.get("role") == "coordinator" and u.get("active", True) for u in data["users"].values())


def get_user(email: str) -> dict[str, Any] | None:
    return load_state()["users"].get(email.strip().lower())


def company_record(state: dict[str, Any], company_key: str) -> dict[str, Any]:
    rec = state["companies"].get(company_key) or {}
    status = rec.get("outreach_status") or "not_started"
    if status not in COMPANY_STATUS_LABELS:
        status = "not_started"
    return {
        "display": rec.get("display", ""),
        "relationship": rec.get("relationship", "standard"),
        "note": rec.get("note", ""),
        "do_not_nudge": bool(rec.get("do_not_nudge") or rec.get("relationship") == "do_not_nudge"),
        "preferred_email": rec.get("preferred_email", ""),
        "outreach_status": status,
        "outreach_label": COMPANY_STATUS_LABELS[status],
        "outreach_remarks": rec.get("outreach_remarks", ""),
        "outreach_by": rec.get("outreach_by", ""),
        "outreach_by_name": rec.get("outreach_by_name", ""),
        "outreach_at": rec.get("outreach_at", ""),
    }


def is_onboarded(user: dict[str, Any] | None) -> bool:
    if not user:
        return False
    return bool(user.get("onboarded") or user.get("password_hash"))


def member_status(user: dict[str, Any]) -> str:
    if not user.get("active", True):
        return "removed"
    if is_onboarded(user):
        return "active"
    return "invite pending"


def desk_pool(state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    data = state if state is not None else load_state()
    people = [
        u
        for u in data["users"].values()
        if u.get("active", True) and is_onboarded(u) and u.get("role") in DESK_ROLES
    ]
    people.sort(key=lambda u: ((u.get("name") or "").lower(), u.get("email") or ""))
    return people


def next_round_robin(state: dict[str, Any]) -> dict[str, Any] | None:
    pool = desk_pool(state)
    if not pool:
        return None
    idx = int(state.get("rr_index") or 0) % len(pool)
    pick = pool[idx]
    state["rr_index"] = (idx + 1) % len(pool)
    return pick


def assign_contacts(
    state: dict[str, Any],
    emails: list[str],
    member_email: str,
    actor: str,
    company_key: str = "",
) -> None:
    member_email = member_email.strip().lower()
    for email in emails:
        email = email.strip().lower()
        if not email:
            continue
        state.setdefault("assignments", {})[email] = {
            "ctm": member_email,
            "at": _now(),
            "by": actor,
            "company_key": company_key,
        }


def house_assignee(state: dict[str, Any], emails: list[str]) -> str:
    for email in emails:
        asg = (state.get("assignments") or {}).get(email.strip().lower()) or {}
        ctm = (asg.get("ctm") or "").strip().lower()
        if ctm:
            member = (state.get("users") or {}).get(ctm) or {}
            if member.get("active", True) and is_onboarded(member) and member.get("role") in DESK_ROLES:
                return ctm
    return ""


def already_mailed_email(state: dict[str, Any], email: str) -> dict[str, Any] | None:
    email = email.strip().lower()
    for row in reversed(state["ledger"]):
        if row.get("email") == email and row.get("status") == "sent":
            return row
    return None


def active_team(state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    data = state if state is not None else load_state()
    return [
        u
        for u in data["users"].values()
        if u.get("active", True) and u.get("onboarded")
    ]


def progress_for(state: dict[str, Any], email: str | None = None) -> dict[str, int]:
    sent = skipped = 0
    for row in state.get("ledger", []):
        if email and row.get("sent_by") != email:
            continue
        if row.get("status") == "sent":
            sent += 1
        elif row.get("status") == "skipped":
            skipped += 1
    assigned = 0
    if email:
        assigned = sum(1 for v in state.get("assignments", {}).values() if v.get("ctm") == email)
    elif email is None:
        assigned = len(state.get("assignments", {}))
    return {"sent": sent, "skipped": skipped, "assigned": assigned}


def already_mailed_company(state: dict[str, Any], company_key: str) -> dict[str, Any] | None:
    if not company_key:
        return None
    for row in reversed(state["ledger"]):
        if row.get("company_key") == company_key and row.get("status") == "sent":
            return row
    return None
