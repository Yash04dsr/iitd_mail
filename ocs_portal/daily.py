"""Weekday 10:00 IST recruiter follow-up send from the desk mailbox."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any

from ocs_portal import store

DAILY_ACTOR = "system:daily"
DAILY_NAME = "Daily 10:00 send"
_SCHEDULER_STARTED = False
_SCHEDULER_LOCK = threading.Lock()


def _portal():
    from ocs_portal import app as portal

    return portal


def ocs_saved_creds() -> tuple[str, str] | None:
    """OCS passwords are not kept on disk. Daily send stays off until that changes."""
    return None


def run_daily_nudge(*, force: bool = False) -> dict[str, Any]:
    """Scan OCS and send one desk-mail follow-up per new idle company.

    Never runs Saturday/Sunday. Never sends a second mail to the same
    recruiter or company. Always From the linked desk mailbox.
    """
    portal = _portal()
    core = portal.core
    today = datetime.now(store.IST).date()
    allowed = core.auto_send_days(portal.cfg(), today)
    result: dict[str, Any] = {
        "at": store._now(),
        "day": today.isoformat(),
        "days_ago": sorted(allowed),
        "sent": 0,
        "skipped": 0,
        "blocked": 0,
        "error": "",
        "status": "ok",
    }
    if not allowed:
        result["status"] = "weekend"
        result["error"] = "No Saturday or Sunday send."
        _save_daily(result)
        return result

    if not force:
        prev = (store.load_state().get("daily") or {}).get("ran_on")
        if prev == today.isoformat():
            result["status"] = "already"
            result["error"] = "Today's 10:00 send already finished."
            return result

    desk = portal.desk_smtp_creds()
    if not desk:
        result["status"] = "need_desk"
        result["error"] = "Link the desk mailbox on Mail before the 10:00 send can run."
        _save_daily(result)
        return result

    ocs_creds = ocs_saved_creds()
    if not ocs_creds:
        result["status"] = "need_ocs"
        result["error"] = "Save OCS username and password on the OCS page for the 10:00 send."
        _save_daily(result)
        return result

    login, password, from_addr = desk
    try:
        token = core.login_admin(ocs_creds[0], ocs_creds[1], portal.cfg())
        portal.VAULT.put_ocs_token(token)
        core.set_ocs_token(token)
        recruiters = core.fetch_recruiters(portal.cfg())
        jds = core.fetch_jds(portal.cfg())
        targets = core.find_targets(recruiters, jds, portal.cfg(), days_ago=allowed)
        core.merge_tracker(portal.cfg(), targets)
    except core.OcsError as exc:
        result["status"] = "ocs_error"
        result["error"] = str(exc)
        _save_daily(result)
        return result

    pool = store.desk_pool()
    if not pool:
        result["status"] = "need_team"
        result["error"] = "No active CTM/EXE is onboarded, so nothing was assigned or sent."
        _save_daily(result)
        return result

    state = store.load_state()
    one_per = bool(portal.portal_cfg().get("one_mail_per_company", True))
    houses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for raw in targets:
        row = asdict(raw)
        key = row.get("company_key") or portal.company_key_of(row.get("company_name"))
        row["company_key"] = key
        rel = store.company_record(state, key)
        if rel["do_not_nudge"]:
            result["blocked"] += 1
            continue
        if store.already_mailed_email(state, row["email"]):
            result["skipped"] += 1
            continue
        if one_per and store.already_mailed_company(state, key):
            result["skipped"] += 1
            continue
        if key not in houses:
            order.append(key)
        houses[key].append(row)

    system = {"email": DAILY_ACTOR, "name": DAILY_NAME, "role": "coordinator"}
    triage = core.load_triage_config()
    creds = (login, password)

    for key in order:
        members = houses[key]
        emails = [m["email"] for m in members]
        chosen = members[0]

        def place(st, emails=emails, key=key):
            assignee = store.house_assignee(st, emails)
            if not assignee:
                pick = store.next_round_robin(st)
                if not pick:
                    return None
                assignee = pick["email"]
                store.assign_contacts(st, emails, assignee, DAILY_ACTOR, key)
            return assignee

        assignee = store.mutate(place)
        if not assignee:
            result["blocked"] += 1
            continue
        member = store.get_user(assignee) or {}
        chosen = {**chosen, "assigned_to": assignee, "assigned_name": member.get("name") or ""}
        send_keys = [f"email:{chosen['email']}", f"company:{key}"]
        clash = portal._claim(send_keys)
        if clash:
            result["blocked"] += 1
            continue
        try:
            portal._send_one(chosen, system, creds, triage, from_addr)
            result["sent"] += 1
            time.sleep(1.5)
        except core.OcsError as exc:
            result["blocked"] += 1
            result["error"] = str(exc)
        finally:
            portal._release(send_keys)

    result["status"] = "ok"
    if not force:
        result["ran_on"] = today.isoformat()
    _save_daily(result)
    return result


def _save_daily(result: dict[str, Any]) -> None:
    def write(state):
        daily = dict(state.get("daily") or {})
        if result.get("ran_on"):
            daily["ran_on"] = result["ran_on"]
        daily["last"] = {k: v for k, v in result.items() if k != "ran_on"}
        state["daily"] = daily
        store.audit(state, DAILY_ACTOR, "daily", result.get("status") or "ok")

    store.mutate(write)


def seconds_until_next_run() -> float:
    now = datetime.now(store.IST)
    target = now.replace(hour=10, minute=0, second=0, microsecond=0)
    if now >= target:
        target += timedelta(days=1)
    while target.weekday() >= 5:
        target += timedelta(days=1)
    return max(1.0, (target - now).total_seconds())


def _scheduler_loop() -> None:
    now = datetime.now(store.IST)
    if now.weekday() < 5 and now.hour == 10 and now.minute < 20:
        try:
            run_daily_nudge()
        except Exception:
            pass
    while True:
        time.sleep(seconds_until_next_run())
        try:
            run_daily_nudge()
        except Exception:
            time.sleep(60)


def start_daily_scheduler() -> None:
    """Not started until the placement@ 10:00 job is turned on."""
    return
