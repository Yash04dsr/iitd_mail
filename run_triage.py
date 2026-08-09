#!/usr/bin/env python3
"""
OCS Email Triage Orchestrator.

Daily entry point that:
1. Fetches recent emails from IMAP (or reads from JSON export for offline mode)
2. Filters out replies/threads already being handled
3. Classifies each email (intent + spam filter)
4. Generates draft replies for genuine hiring emails and queries
5. Saves drafts to IMAP Drafts folder (or local file in offline mode)
6. Logs all results

Usage:
    # Live mode (fetch from IMAP, save drafts to IMAP)
    python run_triage.py

    # Offline mode (use JSON export, save drafts to local file)
    python run_triage.py --offline --input inbox_export.json --sample 20

    # Dry run (classify only, no drafts)
    python run_triage.py --offline --input inbox_export.json --sample 10 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

from email_fetcher import EmailRecord, fetch_recent_emails, parse_email, is_already_replied
from classify import classify_email, ClassificationResult
from draft_reply import generate_hiring_reply, generate_hiring_off_batch_reply, generate_query_reply, DraftReply
from save_draft import save_draft_to_imap, save_draft_to_file

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
LOGS_DIR = BASE_DIR / "logs"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _load_emails_from_json(path: str, limit: int | None = None) -> list[EmailRecord]:
    """Load emails from a JSON export file (offline mode)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if limit:
        data = data[:limit]

    records = []
    for item in data:
        sender_raw = item.get("from", "")
        body = item.get("body", "")
        date = item.get("date", "")
        subject = item.get("subject", "")

        from email.utils import parseaddr
        name, email_addr = parseaddr(sender_raw)
        domain = email_addr.split("@")[1].lower() if "@" in email_addr else ""

        is_reply = subject.lower().startswith("re:") if subject else False
        if not is_reply and body:
            import re as _re
            # Match "On <date> ... wrote:" pattern (actual reply chains),
            # NOT "On behalf of" or other casual uses of "On"
            reply_pattern = _re.compile(
                r"On\s+\w+.*wrote\s*:", _re.IGNORECASE | _re.DOTALL
            )
            first_500 = body[:500]
            is_reply = bool(reply_pattern.search(first_500))

        record = EmailRecord(
            subject=subject,
            sender_name=name or (email_addr.split("@")[0] if email_addr else ""),
            sender_email=email_addr.lower(),
            sender_domain=domain,
            sender_raw=sender_raw,
            date=date,
            body=body,
            is_reply=is_reply,
        )
        records.append(record)

    return records


@dataclass
class TriageResult:
    email: EmailRecord
    classification: ClassificationResult
    draft: DraftReply | None = None
    draft_saved: bool = False
    error: str = ""


def _log_results(results: list[TriageResult], log_path: Path) -> None:
    """Write triage results to a JSON log file."""
    log_data = []
    for r in results:
        entry = {
            "sender": r.email.sender_raw,
            "sender_email": r.email.sender_email,
            "sender_domain": r.email.sender_domain,
            "subject": r.email.subject,
            "date": r.email.date,
            "classification": {
                "intent": r.classification.intent,
                "intent_confidence": r.classification.intent_confidence,
                "intent_reason": r.classification.intent_reason,
                "is_genuine": r.classification.is_genuine,
                "spam_confidence": r.classification.spam_confidence,
                "spam_reason": r.classification.spam_reason,
                "domain_blocked": r.classification.domain_blocked,
                "draft_variant": r.classification.draft_variant,
                "skipped": r.classification.skipped,
                "skip_reason": r.classification.skip_reason,
            },
            "draft_generated": r.draft is not None,
            "draft_saved": r.draft_saved,
            "draft_type": r.draft.reply_type if r.draft else None,
            "error": r.error,
        }
        log_data.append(entry)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)


def _print_summary(results: list[TriageResult]) -> None:
    """Print a summary table of triage results."""
    total = len(results)
    skipped = sum(1 for r in results if r.classification.skipped)
    hiring = sum(1 for r in results if r.classification.intent == "hiring")
    genuine = sum(1 for r in results if r.classification.intent == "hiring" and r.classification.is_genuine)
    off_batch = sum(1 for r in results if r.classification.draft_variant == "hiring_off_batch")
    spam = sum(1 for r in results if r.classification.intent == "hiring" and r.classification.is_genuine is False)
    queries = sum(1 for r in results if r.classification.intent == "query")
    notices = sum(1 for r in results if r.classification.intent == "iitd_notices")
    non_rel = sum(1 for r in results if r.classification.intent == "non_relevant")
    drafted = sum(1 for r in results if r.draft is not None)
    saved = sum(1 for r in results if r.draft_saved)
    errors = sum(1 for r in results if r.error)

    print("\n" + "=" * 60)
    print("OCS EMAIL TRIAGE SUMMARY")
    print("=" * 60)
    print(f"  Total emails processed:   {total}")
    print(f"  Skipped (replies/threads): {skipped}")
    print(f"  ---")
    print(f"  Hiring emails:            {hiring}")
    print(f"    Genuine (on-season):    {genuine - off_batch}")
    print(f"    Genuine (off-batch):    {off_batch}")
    print(f"    Spam/blocked:           {spam}")
    print(f"  Query emails:             {queries}")
    print(f"  IITD Notices:             {notices}")
    print(f"  Non-relevant:             {non_rel}")
    print(f"  ---")
    print(f"  Drafts generated:         {drafted}")
    print(f"  Drafts saved:             {saved}")
    print(f"  Errors:                   {errors}")
    print("=" * 60)

    if genuine > 0 or queries > 0:
        print("\nActionable emails:")
        for r in results:
            if r.draft:
                status = "SAVED" if r.draft_saved else "GENERATED"
                print(f"  [{status}] [{r.draft.reply_type.upper()}] To: {r.draft.to} | {r.email.subject[:50]}")

    if errors > 0:
        print("\nErrors:")
        for r in results:
            if r.error:
                print(f"  {r.email.sender_email}: {r.error}")


def run_triage(
    *,
    offline: bool = False,
    input_path: str | None = None,
    sample: int | None = None,
    dry_run: bool = False,
    hours: int | None = None,
    save_to_file: str | None = None,
) -> list[TriageResult]:
    """
    Main triage pipeline.

    Args:
        offline: Use JSON export instead of live IMAP
        input_path: Path to JSON export (offline mode)
        sample: Limit number of emails to process
        dry_run: Classify only, don't generate or save drafts
        hours: Override fetch_hours from config
        save_to_file: Save drafts to local JSON file instead of IMAP
    """
    config = _load_config()
    fetch_hours = hours or config.get("fetch_hours", 24)

    print(f"OCS Email Triage - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: {'OFFLINE' if offline else 'LIVE'} | Dry run: {dry_run}")

    if offline:
        if not input_path:
            print("ERROR: --input required in offline mode", file=sys.stderr)
            sys.exit(1)
        print(f"Loading emails from: {input_path}")
        emails = _load_emails_from_json(input_path, limit=sample)
    else:
        print(f"Fetching emails from last {fetch_hours} hours...")
        emails = fetch_recent_emails(hours=fetch_hours)
        if sample:
            emails = emails[:sample]

    print(f"Found {len(emails)} emails to process\n")

    results = []
    seen_senders: dict[str, str] = {}  # sender_email -> subject (batch dedup)

    drafts_folder = config.get("imap", {}).get("drafts_folder", "OCS-Triage-Drafts")
    check_sent = not offline

    for i, email in enumerate(emails, 1):
        sender_display = email.sender_email or email.sender_raw[:40]
        subject_display = (email.subject or "(no subject)")[:50]
        print(f"[{i}/{len(emails)}] {sender_display} | {subject_display}")

        try:
            # In live mode, check Sent + Drafts folders for existing replies
            if check_sent and email.message_id and not email.is_reply:
                reply_check = is_already_replied(
                    message_id=email.message_id,
                    sender_email=email.sender_email,
                    subject=email.subject,
                    sent_folder="Sent",
                    drafts_folder=drafts_folder,
                )
                if reply_check["replied"]:
                    print(f"  -> SKIPPED: Already {reply_check['source']} — {reply_check['details']}")
                    results.append(TriageResult(
                        email=email,
                        classification=ClassificationResult(
                            intent="skipped",
                            intent_confidence=1.0,
                            intent_reason=f"Already replied ({reply_check['source']})",
                            skipped=True,
                            skip_reason=reply_check["details"],
                        ),
                    ))
                    continue

            # NeMo input rails: check for prompt injection in email body
            try:
                from ocs_guardrails import check_input_rails
                if not check_input_rails(email.body):
                    print(f"  -> BLOCKED by input rails (possible prompt injection)")
                    results.append(TriageResult(
                        email=email,
                        classification=ClassificationResult(
                            intent="blocked",
                            intent_confidence=1.0,
                            intent_reason="Blocked by NeMo input rails (adversarial content detected)",
                            skipped=True,
                            skip_reason="Input rails blocked",
                        ),
                    ))
                    continue
            except (ImportError, Exception):
                pass

            classification = classify_email(
                sender=email.sender_raw,
                sender_domain=email.sender_domain,
                subject=email.subject,
                body=email.body,
                is_reply=email.is_reply,
                config=config,
            )

            print(f"  -> {classification.intent} (conf: {classification.intent_confidence:.2f}) | {classification.intent_reason[:60]}")

            if classification.intent == "hiring" and classification.is_genuine is not None:
                label = "GENUINE" if classification.is_genuine else "SPAM/BLOCKED"
                print(f"  -> Spam check: {label} | {classification.spam_reason or ''}")

            result = TriageResult(email=email, classification=classification)

            # Batch deduplication: skip draft if same sender already processed
            dedup_key = email.sender_email.lower().strip()
            if dedup_key and dedup_key in seen_senders and classification.intent in ("hiring", "query"):
                prev_subj = seen_senders[dedup_key]
                print(f"  -> DEDUP: Same sender already processed (prev: '{prev_subj[:40]}'), skipping draft")
                results.append(result)
                continue
            if dedup_key and classification.intent in ("hiring", "query"):
                seen_senders[dedup_key] = email.subject or ""

            if not dry_run and not classification.skipped:
                draft = None

                if classification.intent == "iitd_notices":
                    print(f"  -> IITD NOTICES: will be moved to notices folder")
                    result.draft = None

                elif classification.intent == "hiring" and classification.is_genuine:
                    if classification.draft_variant == "hiring_off_batch":
                        draft = generate_hiring_off_batch_reply(
                            sender_raw=email.sender_raw,
                            sender_email=email.sender_email,
                            subject=email.subject,
                            body=email.body,
                            message_id=email.message_id,
                            references=email.references,
                            date=email.date,
                            config=config,
                        )
                        print(f"  -> OFF-BATCH hiring: season clarification reply generated")
                    else:
                        draft = generate_hiring_reply(
                            sender_raw=email.sender_raw,
                            sender_email=email.sender_email,
                            subject=email.subject,
                            body=email.body,
                            message_id=email.message_id,
                            references=email.references,
                            date=email.date,
                            config=config,
                        )

                elif classification.intent == "query":
                    try:
                        draft = generate_query_reply(
                            sender_raw=email.sender_raw,
                            sender_email=email.sender_email,
                            subject=email.subject,
                            body=email.body,
                            message_id=email.message_id,
                            references=email.references,
                            date=email.date,
                            config=config,
                        )
                    except Exception as e:
                        result.error = f"Query reply generation failed: {e}"
                        print(f"  -> ERROR generating query reply: {e}")

                if draft:
                    result.draft = draft

                    if save_to_file or offline:
                        out_path = save_to_file or str(BASE_DIR / "draft_replies.json")
                        save_draft_to_file(draft, out_path)
                        result.draft_saved = True
                        print(f"  -> Draft saved to file: {out_path}")
                    else:
                        try:
                            saved = save_draft_to_imap(draft, config=config)
                            result.draft_saved = saved
                            if saved:
                                print(f"  -> Draft saved to IMAP Drafts folder")
                            else:
                                print(f"  -> WARNING: Failed to save draft to IMAP")
                        except Exception as e:
                            result.error = f"IMAP draft save failed: {e}"
                            print(f"  -> ERROR saving to IMAP: {e}")
                            save_draft_to_file(draft, str(BASE_DIR / "draft_replies_fallback.json"))
                            result.draft_saved = True
                            print(f"  -> Fallback: draft saved to local file")

                elif classification.intent == "iitd_notices" and not offline:
                    notices_folder = config.get("imap", {}).get("notices_folder", "IITD-Notices")
                    try:
                        from email_fetcher import move_to_folder
                        moved = move_to_folder(email.message_id, notices_folder)
                        if moved:
                            print(f"  -> Moved to {notices_folder} folder")
                        else:
                            print(f"  -> NOTE: Could not move to {notices_folder} (no message_id or move failed)")
                    except (ImportError, AttributeError):
                        print(f"  -> NOTE: move_to_folder not available; tag for manual move to {notices_folder}")
                    except Exception as e:
                        print(f"  -> WARNING: Failed to move to {notices_folder}: {e}")

            results.append(result)

        except Exception as e:
            print(f"  -> ERROR: {e}")
            from classify import ClassificationResult as _CR
            results.append(TriageResult(
                email=email,
                classification=_CR(
                    intent="error",
                    intent_confidence=0.0,
                    intent_reason=str(e),
                ),
                error=str(e),
            ))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"triage_{timestamp}.json"
    _log_results(results, log_path)
    print(f"\nLog saved to: {log_path}")

    _print_summary(results)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="OCS Email Triage - Classify and draft replies to placement emails"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use JSON export file instead of live IMAP",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Path to JSON email export (required in offline mode)",
    )
    parser.add_argument(
        "--sample", "-n",
        type=int,
        help="Process only the first N emails",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Classify only, don't generate or save drafts",
    )
    parser.add_argument(
        "--hours",
        type=int,
        help="Override how many hours back to fetch (live mode)",
    )
    parser.add_argument(
        "--save-to-file",
        type=str,
        help="Save drafts to local JSON file instead of IMAP",
    )
    args = parser.parse_args()

    run_triage(
        offline=args.offline,
        input_path=args.input,
        sample=args.sample,
        dry_run=args.dry_run,
        hours=args.hours,
        save_to_file=args.save_to_file,
    )


if __name__ == "__main__":
    main()
