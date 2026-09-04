"""Manage Recruiter — local IITD-Wi-Fi portal for coordinator + CTMs."""

from __future__ import annotations

import secrets
import socket
import threading
import uuid
from collections import defaultdict
from datetime import timedelta
from functools import wraps
from typing import Any

from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import ocs_followup as core
from ocs_portal import store
from ocs_portal.vault import SecretVault

def _app_secret() -> bytes:
    path = store.STATE_PATH.with_name("ocs_portal_secret.key")
    if path.exists():
        return path.read_bytes()
    key = uuid.uuid4().bytes + uuid.uuid4().bytes
    path.write_bytes(key)
    return key


app = Flask(__name__)
app.secret_key = _app_secret()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)
app.config["TEMPLATES_AUTO_RELOAD"] = True

VAULT = SecretVault()
DESK_VAULT_KEY = "desk"
SEND_LOCK = threading.Lock()
IN_FLIGHT: set[str] = set()

ROLE_TITLE = {
    "coordinator": "Overall Coordinator (UG), Manage Recruiter",
    "ctm": "Central Team Member, Manage Recruiter",
    "exe": "Executive, Manage Recruiter",
}
ROLE_POSITION = {
    "coordinator": "Overall Coordinator (UG)",
    "ctm": "Central Team Member",
    "exe": "Executive",
}
DESK_ROLES = ("ctm", "exe")
ROLE_LABEL = {
    "coordinator": "Coordinator",
    "ctm": "CTM",
    "exe": "EXE",
}


def cfg() -> dict:
    return core.load_followup_config()


def portal_cfg() -> dict:
    return cfg().get("portal", {})


def company_key_of(name: str | None, email_company: str | None = None) -> str:
    key = core.normalize_company(name)
    aliases = portal_cfg().get("company_aliases") or {}
    return aliases.get(key, key) or core.normalize_company(email_company)


def current_user() -> dict | None:
    email = session.get("user")
    if not email:
        return None
    user = store.get_user(email)
    if not user or not user.get("active", True):
        session.clear()
        return None
    return user


def is_coord(user: dict | None = None) -> bool:
    person = user or current_user()
    return bool(person and person.get("role") == "coordinator")


def team_view_users() -> list[dict[str, Any]]:
    return [
        {**u, "status_label": store.member_status(u)}
        for u in sorted(
            store.load_state()["users"].values(),
            key=lambda u: (u.get("role") or "", u.get("name") or ""),
        )
    ]


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login"))
        return fn(*args, **kwargs)

    return wrapper


def coordinator_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            return redirect(url_for("login"))
        if not is_coord(user):
            flash("Only the coordinator can open that page.", "error")
            return redirect(url_for("queue"))
        return fn(*args, **kwargs)

    return wrapper


def apply_token() -> None:
    ensure_ocs_token()
    core.set_ocs_token(VAULT.get_ocs_token())


def _session_ttl() -> int:
    return int(portal_cfg().get("session_minutes", 20)) * 60


def attach_personal_mail(login: str, password: str) -> None:
    sid = session.setdefault("sid", uuid.uuid4().hex)
    VAULT.put_mail_password(sid, login.strip(), password, ttl_sec=_session_ttl())


def ensure_ocs_token() -> None:
    status = VAULT.ocs_status()
    if status.get("present") and not status.get("expired"):
        return
    sid = session.get("sid")
    creds = VAULT.get_ocs_login(sid) if sid else None
    if not creds:
        return
    username, password = creds
    VAULT.put_ocs_token(core.login_admin(username, password, cfg()))


def unlock_mail_session(user: dict, portal_password: str) -> bool:
    sid = session.setdefault("sid", uuid.uuid4().hex)
    VAULT.put_mail_password(f"portal:{sid}", "portal", portal_password, ttl_sec=_session_ttl())
    return True


def session_portal_password() -> str | None:
    sid = session.get("sid")
    if not sid:
        return None
    got = VAULT.get_mail_password(f"portal:{sid}")
    return got[1] if got else None


def session_mail_creds() -> tuple[str, str] | None:
    sid = session.get("sid")
    if not sid:
        return None
    return VAULT.get_mail_password(sid)


def signer_from(user: dict) -> dict[str, str]:
    role = user.get("role") or "ctm"
    return {
        "name": user.get("name") or "OCS Team",
        "email": user.get("email") or "",
        "phone": user.get("phone") or "",
        "linkedin": user.get("linkedin") or "",
        "title": user.get("title") or ROLE_TITLE.get(role, "OCS IIT Delhi"),
        "position": ROLE_POSITION.get(role, "Central Team Member"),
        "role": role,
    }


def mailbox_record() -> dict[str, Any]:
    return dict(store.load_state().get("mailbox") or {})


def desk_smtp_creds() -> tuple[str, str, str] | None:
    box = mailbox_record()
    from_addr = (box.get("from_address") or "").strip()
    got = VAULT.get_mail_password(DESK_VAULT_KEY)
    if not got or not from_addr:
        return None
    login, password = got
    login = (box.get("smtp_login") or login or "").strip()
    if not (login and password):
        return None
    return login, password, from_addr


def default_desk_from() -> str:
    return (mailbox_record().get("from_address") or portal_cfg().get("desk_from") or "placement@iitd.ac.in").strip()


def send_options(user: dict | None = None) -> dict[str, Any]:
    person = user or current_user() or {}
    desk_ok = desk_smtp_creds() is not None
    personal_ok = bool(session_mail_creds())
    coord = person.get("role") == "coordinator"
    via = session.get("send_via")
    if coord:
        via = "personal"
    elif via not in {"desk", "personal"}:
        via = "desk" if desk_ok else "personal"
    if via == "desk" and (not desk_ok or coord):
        via = "personal"
    if via == "personal" and not personal_ok and desk_ok and not coord:
        via = "desk"
    return {
        "desk_ready": desk_ok and not coord,
        "personal_ready": personal_ok,
        "desk_from": default_desk_from(),
        "personal_from": person.get("email") or "",
        "default": via,
        "any_ready": personal_ok if coord else (desk_ok or personal_ok),
        "coord_personal_only": coord,
    }


def resolve_send(via: str, user: dict) -> tuple[tuple[str, str], str]:
    if via == "personal":
        creds = session_mail_creds()
        if not creds:
            raise core.OcsError(
                "Link your IITD webmail on Mail before sending from your address."
            )
        login, password = creds
        from_addr = user.get("email") or f"{login}@iitd.ac.in"
        return (login, password), from_addr
    creds = desk_smtp_creds()
    if not creds:
        raise core.OcsError(
            "No desk mailbox is linked. A coordinator can link placement@ (or another address) on Mail."
        )
    login, password, from_addr = creds
    return (login, password), from_addr


def mail_signer(row: dict, sender: dict) -> dict[str, str]:
    assigned = (row.get("assigned_to") or "").strip().lower()
    if assigned:
        member = store.get_user(assigned)
        if member and member.get("active", True):
            return signer_from(member)
    if sender.get("role") in DESK_ROLES:
        return signer_from(sender)
    return {
        "name": "Manage Recruiter team",
        "email": "",
        "phone": "",
        "linkedin": "",
        "title": ROLE_TITLE["ctm"],
        "position": ROLE_POSITION["ctm"],
        "role": "ctm",
    }


def build_mail(row: dict, user: dict, from_addr: str = "") -> tuple[str, str, str]:
    signer = mail_signer(row, user)
    body = core.build_email_body(row, cfg(), signer=signer)
    cc = core._cc_list(cfg(), signer, from_addr=from_addr)
    if user.get("role") == "coordinator":
        placement = "placement@iitd.ac.in"
        parts = [p.strip() for p in cc.split(",") if p.strip()]
        if placement.lower() not in {p.lower() for p in parts}:
            parts.insert(0, placement)
        cc = ", ".join(parts)
    return cfg()["mail"]["subject"], body, cc


def house_emails(company_key: str) -> list[str]:
    if not company_key:
        return []
    return [r["email"] for r in core.current_queue(cfg()) if r.get("company_key") == company_key]


def bind_round_robin(row: dict, actor_email: str) -> dict:
    key = row.get("company_key") or ""
    emails = house_emails(key) or [row["email"]]

    def place(state):
        assignee = store.house_assignee(state, emails) or (row.get("assigned_to") or "").strip().lower()
        member = store.get_user(assignee) if assignee else None
        if (
            assignee
            and member
            and member.get("active", True)
            and store.is_onboarded(member)
            and member.get("role") in DESK_ROLES
        ):
            store.assign_contacts(state, emails, assignee, actor_email, key)
            return assignee
        pick = store.next_round_robin(state)
        if not pick:
            return ""
        store.assign_contacts(state, emails, pick["email"], actor_email, key)
        return pick["email"]

    assignee = store.mutate(place) or ""
    if not assignee:
        return row
    row = dict(row)
    row["assigned_to"] = assignee
    row["assigned_name"] = (store.get_user(assignee) or {}).get("name") or ""
    return row


def enrich_queue() -> list[dict[str, Any]]:
    apply_token()
    state = store.load_state()
    one_per = bool(portal_cfg().get("one_mail_per_company", True))
    assignments = state.get("assignments", {})
    rows = []
    for raw in core.current_queue(cfg()):
        raw = dict(raw)
        raw["company_key"] = raw.get("company_key") or company_key_of(raw.get("company_name"))
        rel = store.company_record(state, raw["company_key"])
        mailed_email = store.already_mailed_email(state, raw["email"])
        mailed_company = store.already_mailed_company(state, raw["company_key"])
        assign = assignments.get(raw["email"]) or {}
        raw["assigned_to"] = assign.get("ctm")
        raw["assigned_name"] = (store.get_user(assign["ctm"]) or {}).get("name") if assign.get("ctm") else ""
        if mailed_email or raw.get("mail_status") == "sent":
            raw["send_state"] = "already_sent"
        elif rel["do_not_nudge"]:
            raw["send_state"] = "do_not_nudge"
        elif one_per and mailed_company:
            raw["send_state"] = "company_already_contacted"
        elif raw.get("mail_status") == "skipped":
            raw["send_state"] = "skipped"
        else:
            raw["send_state"] = "ready"
        raw["relationship"] = rel["relationship"]
        raw["company_note"] = rel["note"]
        raw["preferred_email"] = rel["preferred_email"]
        raw["prior_send"] = mailed_email or mailed_company
        raw["outreach_status"] = rel["outreach_status"]
        raw["outreach_label"] = rel["outreach_label"]
        raw["outreach_remarks"] = rel["outreach_remarks"]
        raw["outreach_by_name"] = rel["outreach_by_name"]
        raw["outreach_at"] = rel["outreach_at"]
        rows.append(raw)
    return rows


def visible_queue(user: dict) -> list[dict[str, Any]]:
    rows = enrich_queue()
    if is_coord(user):
        return rows
    mine = user["email"]
    return [r for r in rows if (r.get("assigned_to") or "").strip().lower() == mine]


def grouped_queue(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        key = row.get("company_key") or row["email"]
        if key not in groups:
            order.append(key)
        groups[key].append(row)
    out = []
    for key in order:
        members = groups[key]
        ready = [m for m in members if m["send_state"] == "ready"]
        out.append(
            {
                "company_key": key,
                "company_name": members[0].get("company_name") or key,
                "relationship": members[0].get("relationship", "standard"),
                "note": members[0].get("company_note", ""),
                "outreach_status": members[0].get("outreach_status", "not_started"),
                "outreach_label": members[0].get("outreach_label", "Not started"),
                "outreach_remarks": members[0].get("outreach_remarks", ""),
                "outreach_by_name": members[0].get("outreach_by_name", ""),
                "outreach_at": members[0].get("outreach_at", ""),
                "contacts": members,
                "ready_count": len(ready),
                "contact_count": len(members),
            }
        )
    return out


def _password_ok(user: dict, password: str) -> bool:
    hashed = user.get("password_hash") or user.get("pin_hash")
    return bool(hashed and check_password_hash(hashed, password))


def _ocs_bar(status: dict) -> str:
    if not status.get("present"):
        return "OCS not connected"
    if status.get("expired"):
        return "OCS expired"
    remaining = status.get("expires_in_sec")
    if remaining:
        return f"OCS connected · {int(remaining) // 60} min"
    return "OCS connected"


@app.context_processor
def inject_globals():
    user = current_user()
    status = VAULT.ocs_status()
    status = {**status, "label": _ocs_bar(status)}
    return {
        "current_user": user,
        "is_coord": is_coord(user),
        "role_label": ROLE_LABEL.get((user or {}).get("role", ""), "Member"),
        "role_labels": ROLE_LABEL,
        "ocs_status": status,
        "mail_ready": send_options(user)["any_ready"] if user else False,
        "send_opts": send_options(user) if user else {},
        "status_choices": store.COMPANY_STATUSES,
        "status_labels": store.COMPANY_STATUS_LABELS,
        "app_name": "OCS Manage Recruiter Portal",
        "nav_path": request.path,
    }


@app.before_request
def _housekeeping():
    VAULT.purge_expired()


@app.route("/setup", methods=["GET", "POST"])
def setup():
    if store.has_admin():
        return redirect(url_for("login"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        login = request.form.get("iitd_login", "").strip()
        iitd_password = request.form.get("iitd_password", "")
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        phone = request.form.get("phone", "").strip()
        if not (name and email and len(password) >= 8):
            flash("Name, IITD email, and a portal password (8+ characters) are required.", "error")
            return render_template("setup.html")
        if password != confirm:
            flash("Portal passwords do not match.", "error")
            return render_template("setup.html")
        if iitd_password:
            if not login:
                flash("Kerberos id is required to link personal IITD mail.", "error")
                return render_template("setup.html")
            try:
                _verify_smtp(login, iitd_password)
            except core.OcsError as exc:
                flash(str(exc), "error")
                return render_template("setup.html")

        def add(state):
            state["users"][email] = {
                "name": name,
                "email": email,
                "role": "coordinator",
                "title": ROLE_TITLE["coordinator"],
                "iitd_login": login,
                "ocs_username": "",
                "phone": phone,
                "linkedin": "",
                "password_hash": generate_password_hash(password),
                "onboarded": True,
                "active": True,
            }
            store.audit(state, email, "setup", "Created first coordinator")

        store.mutate(add)
        session.permanent = True
        session["user"] = email
        unlock_mail_session(store.get_user(email), password)
        if iitd_password and login:
            attach_personal_mail(login, iitd_password)
        flash("Account created. Connect your mail on the Mail page when you want to send.", "ok")
        return redirect(url_for("queue"))
    return render_template("setup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if not store.has_admin():
        return redirect(url_for("setup"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = store.get_user(email)
        if not user or not user.get("active", True):
            flash("Unknown account or the coordinator has removed access.", "error")
            return render_template("login.html")
        if not store.is_onboarded(user):
            flash("Open the invite link you were sent to finish setup.", "error")
            return render_template("login.html")
        if not _password_ok(user, password):
            flash("Wrong email or password.", "error")
            return render_template("login.html")
        session.clear()
        session.permanent = True
        session["user"] = email
        unlock_mail_session(user, password)
        flash(f"Welcome back, {user['name']}.", "ok")
        return redirect(url_for("queue"))
    return render_template("login.html")


@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if not store.has_admin():
        return redirect(url_for("setup"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        iitd_password = request.form.get("iitd_password", "")
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        user = store.get_user(email)
        if (
            not user
            or not user.get("active", True)
            or user.get("role") != "coordinator"
            or not store.is_onboarded(user)
        ):
            flash("No matching coordinator account.", "error")
            return render_template("forgot.html")
        if not iitd_password or len(password) < 8 or password != confirm:
            flash("IITD password and a new portal password (twice) are required.", "error")
            return render_template("forgot.html")
        try:
            _verify_smtp(user.get("iitd_login") or "", iitd_password)
        except core.OcsError as exc:
            flash(str(exc), "error")
            return render_template("forgot.html")

        def reset(state):
            member = state["users"].get(email)
            if not member:
                return
            member["password_hash"] = generate_password_hash(password)
            store.audit(state, email, "forgot_portal", "Coordinator reset portal password via IITD mail login")

        store.mutate(reset)
        session.clear()
        session.permanent = True
        session["user"] = email
        unlock_mail_session(store.get_user(email), password)
        login_id = (store.get_user(email) or {}).get("iitd_login") or ""
        if login_id and iitd_password:
            attach_personal_mail(login_id, iitd_password)
        flash("Password updated.", "ok")
        return redirect(url_for("queue"))
    return render_template("forgot.html")


@app.route("/join/<token>", methods=["GET", "POST"])
def join(token: str):
    state = store.load_state()
    invite = state.get("invites", {}).get(token)
    if not invite:
        flash("This invite is invalid or was revoked.", "error")
        return redirect(url_for("login"))
    email = invite["email"]
    user = store.get_user(email)
    if not user or not user.get("active", True):
        flash("This invite is no longer active.", "error")
        return redirect(url_for("login"))
    if request.method == "POST":
        iitd_password = request.form.get("iitd_password", "")
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        phone = request.form.get("phone", "").strip()
        if not phone or len(password) < 8 or password != confirm:
            flash("Phone and a new portal password (twice) are required.", "error")
            return render_template("join.html", user=user)
        if iitd_password:
            login = user.get("iitd_login") or ""
            if not login:
                flash("This invite has no Kerberos id, so personal IITD mail cannot be linked here.", "error")
                return render_template("join.html", user=user)
            try:
                _verify_smtp(login, iitd_password)
            except core.OcsError as exc:
                flash(str(exc), "error")
                return render_template("join.html", user=user)

        def finish(st):
            member = st["users"].get(email)
            if not member:
                return
            member["password_hash"] = generate_password_hash(password)
            member["onboarded"] = True
            member["phone"] = phone
            dead = [k for k, v in st["invites"].items() if v.get("email") == email]
            for key in dead:
                st["invites"].pop(key, None)
            store.audit(st, email, "onboard", f"{member.get('role')} completed onboarding")

        store.mutate(finish)
        session.clear()
        session.permanent = True
        session["user"] = email
        unlock_mail_session(store.get_user(email), password)
        if iitd_password:
            attach_personal_mail(user.get("iitd_login") or "", iitd_password)
        flash("You are in. Later sign-in is email and portal password. Re-enter IITD on Mail when you need to send.", "ok")
        return redirect(url_for("queue"))
    return render_template("join.html", user=user)


@app.route("/logout")
def logout():
    sid = session.get("sid")
    if sid:
        VAULT.clear_mail_password(sid)
        VAULT.clear_mail_password(f"portal:{sid}")
        VAULT.clear_mail_password(f"ocs:{sid}")
    VAULT.clear_mail_password(DESK_VAULT_KEY)
    VAULT.clear_ocs_token()
    session.clear()
    flash("Signed out.", "ok")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def queue():
    user = current_user()
    error = None
    rows: list[dict[str, Any]] = []
    try:
        rows = visible_queue(user)
    except core.OcsError as exc:
        error = str(exc)
    groups = grouped_queue(rows)
    counts = {
        "ready": sum(1 for r in rows if r["send_state"] == "ready"),
        "held": sum(1 for r in rows if r["send_state"] != "ready"),
        "companies": len(groups),
        "mine": sum(1 for r in rows if r.get("assigned_to") == user["email"]),
    }
    ctms = store.desk_pool()
    return render_template("queue.html", groups=groups, counts=counts, error=error, ctms=ctms)


@app.route("/scan", methods=["POST"])
@login_required
def scan():
    apply_token()
    try:
        recruiters = core.fetch_recruiters(cfg())
        jds = core.fetch_jds(cfg())
        targets = core.find_targets(recruiters, jds, cfg())
        core.merge_tracker(cfg(), targets)
        flash(f"Queue refreshed. {len(targets)} recruiter(s) idle 3 days (Monday also 4–5) with no INF/JNF.", "ok")
    except core.OcsError as exc:
        flash(str(exc), "error")
    return redirect(url_for("queue"))


@app.route("/assign", methods=["POST"])
@coordinator_required
def assign():
    ctm = request.form.get("ctm", "").strip().lower()
    emails = [e.strip().lower() for e in request.form.getlist("emails") if e.strip()]
    actor = current_user()["email"]
    if ctm:
        member = store.get_user(ctm)
        if not member or member.get("role") not in DESK_ROLES or not store.is_onboarded(member) or not member.get("active", True):
            flash("Assign only to an active CTM or EXE.", "error")
            return redirect(url_for("queue"))

    def write(state):
        for email in emails:
            if ctm:
                state["assignments"][email] = {"ctm": ctm, "at": store._now(), "by": actor}
            else:
                state["assignments"].pop(email, None)
        store.audit(state, actor, "assign", f"{len(emails)} contact(s) → {ctm or 'unassigned'}")

    store.mutate(write)
    flash("Assignment updated.", "ok")
    return redirect(url_for("queue"))


@app.route("/token", methods=["GET", "POST"])
@coordinator_required
def token():
    user = current_user()
    if request.method == "POST":
        action = request.form.get("action") or "fetch"
        pasted = (request.form.get("token") or "").strip()
        if action == "clear":
            VAULT.clear_ocs_token()
            flash("OCS session cleared.", "ok")
        elif pasted:
            jwt = core._as_jwt(pasted)
            if not jwt:
                flash("That does not look like an OCS token.", "error")
            else:
                VAULT.put_ocs_token(jwt)
                flash("OCS connected.", "ok")
        elif action == "fetch":
            username = (request.form.get("ocs_username") or user.get("ocs_username") or "").strip()
            password = request.form.get("ocs_password", "")
            sid = session.setdefault("sid", uuid.uuid4().hex)
            stored = VAULT.get_ocs_login(sid)
            if not password and stored and stored[0] == username:
                password = stored[1]
            if not username or not password:
                flash("Enter OCS username and password.", "error")
            else:
                try:
                    jwt = core.login_admin(username, password, cfg())
                    VAULT.put_ocs_token(jwt)
                    VAULT.put_ocs_login(sid, username, password, ttl_sec=_session_ttl())

                    def save(state):
                        member = state["users"].get(user["email"])
                        if member:
                            member["ocs_username"] = username
                        ocs = dict(state.get("ocs_login") or {})
                        ocs["username"] = username
                        ocs["linked_by"] = user["email"]
                        ocs["linked_at"] = store._now()
                        ocs.pop("blob", None)
                        state["ocs_login"] = ocs
                        store.audit(state, user["email"], "ocs_creds", "Connected OCS for this process only")

                    store.mutate(save)
                    flash("OCS connected.", "ok")
                except core.OcsError as exc:
                    flash(str(exc), "error")
        return redirect(url_for("token"))
    sid = session.get("sid")
    ocs_live = bool(VAULT.get_ocs_token()) or bool(sid and VAULT.get_ocs_login(sid))
    return render_template(
        "token.html",
        ocs_username=user.get("ocs_username") or (store.load_state().get("ocs_login") or {}).get("username") or "",
        ocs_saved=ocs_live,
    )


@app.route("/mail", methods=["GET", "POST"])
@login_required
def mail_settings():
    user = current_user()
    box = mailbox_record()
    if request.method == "POST":
        action = request.form.get("action") or ""
        if action == "desk":
            if not is_coord(user):
                flash("Only the coordinator can link the desk mailbox.", "error")
                return redirect(url_for("mail_settings"))
            from_addr = (request.form.get("from_address") or "").strip().lower()
            login = (request.form.get("smtp_login") or "").strip()
            password = request.form.get("smtp_password") or ""
            if not from_addr or "@" not in from_addr:
                flash("Enter the From address, for example placement@iitd.ac.in.", "error")
                return redirect(url_for("mail_settings"))
            if not login:
                login = from_addr.split("@", 1)[0]
            if not password:
                flash("Desk mailbox password is required to link it.", "error")
                return redirect(url_for("mail_settings"))
            try:
                _verify_smtp(login, password)
            except core.OcsError as exc:
                flash(str(exc), "error")
                return redirect(url_for("mail_settings"))
            actor = user["email"]
            VAULT.put_mail_password(DESK_VAULT_KEY, login, password, ttl_sec=_session_ttl())

            def save(state):
                state["mailbox"] = {
                    "from_address": from_addr,
                    "smtp_login": login,
                    "linked_by": actor,
                    "linked_at": store._now(),
                }
                store.audit(state, actor, "mailbox", f"Desk mail {from_addr} for this session only")

            store.mutate(save)
            session["send_via"] = "desk"
            flash(f"Desk mail connected as {from_addr}.", "ok")
            return redirect(url_for("mail_settings"))

        if action == "unlink_desk":
            if not is_coord(user):
                flash("Only the coordinator can unlink the desk mailbox.", "error")
                return redirect(url_for("mail_settings"))
            actor = user["email"]

            def clear(state):
                state["mailbox"] = {}
                store.audit(state, actor, "mailbox", "Unlinked desk mail")

            store.mutate(clear)
            VAULT.clear_mail_password(DESK_VAULT_KEY)
            flash("Desk mailbox cleared.", "ok")
            return redirect(url_for("mail_settings"))

        if action == "personal":
            login = (request.form.get("iitd_login") or user.get("iitd_login") or "").strip()
            password = request.form.get("iitd_password") or ""
            if not login or not password:
                flash("Kerberos id and IITD webmail password are required for personal send.", "error")
                return redirect(url_for("mail_settings"))
            try:
                _verify_smtp(login, password)
            except core.OcsError as exc:
                flash(str(exc), "error")
                return redirect(url_for("mail_settings"))
            actor = user["email"]

            def save(state):
                member = state["users"].get(actor)
                if not member:
                    return
                member["iitd_login"] = login
                store.audit(state, actor, "personal_mail", "Unlocked personal IITD mail for this session")

            store.mutate(save)
            attach_personal_mail(login, password)
            session["send_via"] = "personal"
            flash("Your IITD mail is connected.", "ok")
            return redirect(url_for("mail_settings"))

        if action == "unlink_personal":
            actor = user["email"]
            sid = session.get("sid")

            def clear(state):
                store.audit(state, actor, "personal_mail", "Cleared personal IITD mail from this session")

            store.mutate(clear)
            if sid:
                VAULT.clear_mail_password(sid)
            flash("Your IITD mail was disconnected.", "ok")
            return redirect(url_for("mail_settings"))

    return render_template(
        "mail.html",
        mailbox=box,
        desk_ready=desk_smtp_creds() is not None,
        personal_linked=bool(session_mail_creds()),
        personal_ready=bool(session_mail_creds()),
        default_from=default_desk_from(),
    )


@app.route("/company-status", methods=["POST"])
@login_required
def company_status():
    user = current_user()
    key = (request.form.get("company_key") or "").strip()
    display = (request.form.get("company_name") or "").strip()
    status = (request.form.get("outreach_status") or "not_started").strip()
    remarks = (request.form.get("outreach_remarks") or "").strip()
    if not key:
        flash("Missing company.", "error")
        return redirect(url_for("queue"))
    if status not in store.COMPANY_STATUS_LABELS:
        flash("Unknown company status.", "error")
        return redirect(url_for("queue"))
    if not is_coord(user):
        try:
            visible = {r.get("company_key") for r in visible_queue(user)}
        except core.OcsError:
            visible = set()
        if key not in visible:
            flash("That company is not in your queue.", "error")
            return redirect(url_for("queue"))
    actor = user["email"]

    def save(state):
        rec = state["companies"].setdefault(key, {})
        rec["display"] = display or rec.get("display") or key
        rec.setdefault("relationship", "standard")
        rec["outreach_status"] = status
        rec["outreach_remarks"] = remarks
        rec["outreach_by"] = actor
        rec["outreach_by_name"] = user.get("name") or actor
        rec["outreach_at"] = store._now()
        store.audit(state, actor, "outreach", f"{key} → {status}")

    store.mutate(save)
    flash(f"Saved status: {store.COMPANY_STATUS_LABELS[status]}.", "ok")
    return redirect(url_for("queue"))


@app.route("/team", methods=["GET", "POST"])
@coordinator_required
def team():
    invite_url = None
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        name = request.form.get("name", "").strip()
        login = request.form.get("iitd_login", "").strip()
        phone = request.form.get("phone", "").strip()
        role = request.form.get("role", "ctm")
        if role not in {"coordinator", "ctm", "exe"}:
            role = "ctm"
        if not (email and name and login and phone):
            flash("Name, IITD email, Kerberos id, and phone are required.", "error")
        else:
            token = secrets.token_urlsafe(18)
            actor = current_user()["email"]

            def add(state):
                existing = state["users"].get(email) or {}
                state["users"][email] = {
                    "name": name,
                    "email": email,
                    "role": role,
                    "title": ROLE_TITLE[role],
                    "iitd_login": login,
                    "phone": phone,
                    "linkedin": existing.get("linkedin", ""),
                    "password_hash": existing.get("password_hash"),
                    "onboarded": store.is_onboarded(existing),
                    "active": True,
                }
                dead = [k for k, v in state["invites"].items() if v.get("email") == email]
                for key in dead:
                    state["invites"].pop(key, None)
                if store.is_onboarded(state["users"][email]):
                    store.audit(state, actor, "update_member", f"{role} {email}")
                    return "updated"
                state["invites"][token] = {"email": email, "role": role}
                store.audit(state, actor, "invite", f"{role} {email}")
                return "invited"

            result = store.mutate(add)
            if result == "updated":
                flash(f"{name} updated. They can already sign in.", "ok")
            else:
                invite_url = url_for("join", token=token, _external=True)
                flash(f"{name} added. Share the onboarding link once — they set their own portal password there.", "ok")
    users = team_view_users()
    return render_template("team.html", users=users, invite_url=invite_url)


@app.route("/team/<path:email>/remove", methods=["POST"])
@coordinator_required
def remove_user(email: str):
    email = email.strip().lower()
    actor = current_user()["email"]
    if email == actor:
        flash("You cannot remove your own coordinator account.", "error")
        return redirect(url_for("team"))

    def drop(state):
        user = state["users"].get(email)
        if not user:
            return
        if user.get("role") == "coordinator":
            others = [
                u
                for u in state["users"].values()
                if u.get("role") == "coordinator" and u.get("active") and u.get("email") != email
            ]
            if not others:
                return "last"
        user["active"] = False
        user["onboarded"] = False
        dead = [k for k, v in state["invites"].items() if v.get("email") == email]
        for key in dead:
            state["invites"].pop(key, None)
        store.audit(state, actor, "remove_user", email)
        return "ok"

    result = store.mutate(drop)
    if result == "last":
        flash("Keep at least one active coordinator.", "error")
    else:
        flash("Access removed. They can no longer sign in or send mail.", "ok")
    return redirect(url_for("team"))


@app.route("/team/<path:email>/reinvite", methods=["POST"])
@coordinator_required
def reinvite(email: str):
    email = email.strip().lower()
    user = store.get_user(email)
    if not user or not user.get("active", True):
        flash("Person not found.", "error")
        return redirect(url_for("team"))
    token = secrets.token_urlsafe(18)
    actor = current_user()["email"]

    def write(state):
        dead = [k for k, v in state["invites"].items() if v.get("email") == email]
        for key in dead:
            state["invites"].pop(key, None)
        state["invites"][token] = {"email": email, "role": user.get("role")}
        if email in state["users"]:
            state["users"][email]["onboarded"] = False
        store.audit(state, actor, "reinvite", email)

    store.mutate(write)
    flash("New onboarding link created.", "ok")
    return render_template(
        "team.html",
        users=team_view_users(),
        invite_url=url_for("join", token=token, _external=True),
    )


@app.route("/companies", methods=["GET", "POST"])
@coordinator_required
def companies():
    if request.method == "POST":
        raw_name = request.form.get("company_name", "").strip()
        key = company_key_of(raw_name)
        relationship = request.form.get("relationship", "standard")
        if relationship not in store.RELATIONSHIPS:
            relationship = "standard"
        note = request.form.get("note", "").strip()
        preferred = request.form.get("preferred_email", "").strip().lower()
        actor = current_user()["email"]

        def save(state):
            existing = state["companies"].get(key) or {}
            state["companies"][key] = {
                **existing,
                "display": raw_name,
                "relationship": relationship,
                "do_not_nudge": relationship == "do_not_nudge",
                "note": note,
                "preferred_email": preferred,
            }
            store.audit(state, actor, "company", f"{key} → {relationship}")

        store.mutate(save)
        flash(f"Saved relationship for {raw_name}.", "ok")
        return redirect(url_for("companies"))
    return render_template(
        "companies.html",
        records=store.load_state()["companies"],
        relationships=store.RELATIONSHIPS,
    )


@app.route("/progress")
@login_required
def progress():
    user = current_user()
    state = store.load_state()
    mine = store.progress_for(state, user["email"])
    mine["pending"] = sum(
        1
        for email, asg in state.get("assignments", {}).items()
        if asg.get("ctm") == user["email"]
    )
    teams = []
    if is_coord(user):
        for member in sorted(state["users"].values(), key=lambda u: u.get("name") or ""):
            if not member.get("active"):
                continue
            stats = store.progress_for(state, member["email"])
            stats["pending"] = sum(
                1
                for asg in state.get("assignments", {}).values()
                if asg.get("ctm") == member["email"]
            )
            teams.append({**member, **stats})
    ledger = [
        row
        for row in reversed(state["ledger"])
        if is_coord(user) or row.get("sent_by") == user["email"]
    ][:80]
    outreach = []
    seen: set[str] = set()
    try:
        for row in visible_queue(user):
            key = row.get("company_key") or ""
            if not key or key in seen:
                continue
            seen.add(key)
            outreach.append(
                {
                    "company_key": key,
                    "display": row.get("company_name") or key,
                    "outreach_status": row.get("outreach_status") or "not_started",
                    "outreach_label": row.get("outreach_label") or "Not started",
                    "outreach_remarks": row.get("outreach_remarks") or "",
                    "outreach_by_name": row.get("outreach_by_name") or "",
                    "outreach_at": row.get("outreach_at") or "",
                    "assigned_name": row.get("assigned_name") or "",
                }
            )
    except core.OcsError:
        pass
    if is_coord(user):
        for key, rec in sorted(state.get("companies", {}).items()):
            if key in seen:
                continue
            row = store.company_record(state, key)
            outreach.append(
                {
                    "company_key": key,
                    "display": rec.get("display") or key,
                    **row,
                    "assigned_name": "",
                }
            )
    return render_template(
        "progress.html",
        mine=mine,
        teams=teams,
        ledger=ledger,
        outreach=outreach,
        daily=(store.load_state().get("daily") or {}).get("last") or {},
        daily_ran_on=(store.load_state().get("daily") or {}).get("ran_on") or "",
    )


@app.route("/status")
@login_required
def status():
    return redirect(url_for("progress"))


@app.route("/daily-run", methods=["POST"])
@coordinator_required
def daily_run():
    flash("The placement@ 10:00 send is off while the portal is in testing. Use the queue to send from your IITD mail.", "ok")
    return redirect(url_for("progress"))


@app.route("/preview/<path:email>")
@login_required
def preview(email: str):
    email = email.strip().lower()
    user = current_user()
    try:
        row = next((r for r in visible_queue(user) if r["email"] == email), None)
    except core.OcsError as exc:
        flash(str(exc), "error")
        return redirect(url_for("queue"))
    if not row:
        flash("That recruiter is not in your queue.", "error")
        return redirect(url_for("queue"))
    opts = send_options(user)
    from_addr = opts["personal_from"] if opts["default"] == "personal" else opts["desk_from"]
    subject, body, cc = build_mail(row, user, from_addr=from_addr)
    return render_template(
        "preview.html",
        row=row,
        body=body,
        subject=subject,
        cc=cc,
        from_addr=from_addr,
    )


def _claim(keys: list[str]) -> list[str]:
    with SEND_LOCK:
        clash = [k for k in keys if k in IN_FLIGHT]
        if clash:
            return clash
        IN_FLIGHT.update(keys)
    return []


def _release(keys: list[str]) -> None:
    with SEND_LOCK:
        for key in keys:
            IN_FLIGHT.discard(key)


@app.route("/act", methods=["POST"])
@login_required
def act():
    user = current_user()
    action = request.form.get("action")
    queue_rows = {r["email"]: r for r in visible_queue(user)}
    emails = [e.strip().lower() for e in request.form.getlist("emails") if e.strip()]
    if action == "send_all":
        seen: set[str] = set()
        emails = []
        for row in queue_rows.values():
            if row.get("send_state") != "ready":
                continue
            key = row.get("company_key") or row["email"]
            if key in seen:
                continue
            seen.add(key)
            emails.append(row["email"])
        action = "send"
    if not emails:
        flash("Select at least one contact, or use Send all ready.", "error")
        return redirect(url_for("queue"))
    creds = None
    from_addr = ""
    if action == "send":
        via = request.form.get("via") or send_options(user)["default"]
        if is_coord(user):
            via = "personal"
        if via not in {"desk", "personal"}:
            via = send_options(user)["default"]
        session["send_via"] = via
        try:
            creds, from_addr = resolve_send(via, user)
        except core.OcsError as exc:
            flash(str(exc), "error")
            return redirect(url_for("mail_settings"))

    apply_token()
    try:
        live_jds = core.fetch_jds(cfg()) if action == "send" else []
    except core.OcsError as exc:
        flash(str(exc), "error")
        return redirect(url_for("queue"))

    by_email = core.jds_by_email(live_jds)
    triage = core.load_triage_config()
    one_per = bool(portal_cfg().get("one_mail_per_company", True))
    sent = skipped = blocked = 0

    for email in emails:
        row = queue_rows.get(email)
        if not row:
            blocked += 1
            continue
        keys = [f"email:{email}", f"company:{row.get('company_key')}"]
        clash = _claim(keys)
        if clash:
            flash(f"{row.get('company_name') or email} is already being handled.", "error")
            blocked += 1
            continue
        try:
            if action == "skip":
                _mark(email, "skipped", user, row, "Skipped without mailing")
                skipped += 1
                continue
            if row["send_state"] != "ready":
                blocked += 1
                continue
            if by_email.get(email):
                _mark(email, "resolved", user, row, "INF/JNF appeared before send")
                blocked += 1
                continue
            state = store.load_state()
            if store.already_mailed_email(state, email) or (
                one_per and store.already_mailed_company(state, row.get("company_key"))
            ):
                blocked += 1
                continue
            if action == "send":
                row = bind_round_robin(row, user["email"])
                _send_one(row, user, creds, triage, from_addr)
                sent += 1
        except core.OcsError as exc:
            flash(f"{email}: {exc}", "error")
            blocked += 1
        finally:
            _release(keys)

    flash(f"Done. Sent {sent}, skipped {skipped}, held back {blocked}.", "ok")
    return redirect(url_for("queue"))


def _mark(email: str, status: str, user: dict, row: dict, detail: str) -> None:
    core.mark_mail_status(cfg(), email, status)

    def write(state):
        state["ledger"].append(
            {
                "email": email,
                "company_key": row.get("company_key"),
                "company_name": row.get("company_name"),
                "sent_at": store._now(),
                "sent_by": user["email"],
                "sent_by_name": user["name"],
                "status": status,
                "from_addr": row.get("from_addr") or "",
            }
        )
        store.audit(state, user["email"], status, f"{email} {detail}")
        if status == "sent":
            key = row.get("company_key") or ""
            if key:
                rec = state["companies"].setdefault(key, {})
                rec.setdefault("display", row.get("company_name") or key)
                rec.setdefault("relationship", "standard")
                if rec.get("outreach_status") in (None, "", "not_started"):
                    rec["outreach_status"] = "mailed"
                    rec["outreach_by"] = user["email"]
                    rec["outreach_by_name"] = user["name"]
                    rec["outreach_at"] = store._now()

    store.mutate(write)


def _send_one(row: dict, user: dict, creds: tuple[str, str], triage: dict, from_addr: str) -> None:
    login, password = creds
    subject, body, cc = build_mail(row, user, from_addr=from_addr)
    msg = core._build_mime(
        to_addr=row["email"],
        subject=subject,
        body=body,
        from_addr=from_addr,
        cc=cc,
    )
    recipients = [row["email"], *[p.strip() for p in cc.split(",") if p.strip()]]
    core.send_smtp(
        msg,
        recipients,
        cfg(),
        triage,
        login=login,
        password=password,
        from_addr=from_addr,
    )
    _mark(row["email"], "sent", user, {**row, "from_addr": from_addr}, f"SMTP accepted from {from_addr}")


def _verify_smtp(login: str, password: str) -> None:
    import smtplib
    import ssl

    host = cfg().get("smtp", {}).get("host", "smtp.iitd.ac.in")
    port = int(cfg().get("smtp", {}).get("port") or 465)
    ctx = ssl.create_default_context()
    try:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as server:
            server.login(login, password)
    except smtplib.SMTPAuthenticationError as exc:
        raise core.OcsError("IITD rejected that Kerberos id / password. Check and try once more.") from exc
    except Exception as exc:
        raise core.OcsError(f"Could not reach IITD mail to verify the password: {exc}") from exc


def lan_urls(port: int) -> list[str]:
    urls = [f"http://127.0.0.1:{port}"]
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.0.0.1", 80))
        ip = probe.getsockname()[0]
        probe.close()
        if not ip.startswith("127."):
            urls.append(f"http://{ip}:{port}")
    except Exception:
        pass
    return list(dict.fromkeys(urls))
