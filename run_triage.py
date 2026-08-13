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
from llm import warmup_models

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

    drafts_folder = config.get("imap", {}).get("drafts_folder", "OCS-Triage-Drafts")
    notices_folder = config.get("imap", {}).get("notices_folder", "IITD-Notices")
    check_sent = not offline

    # Warm both models + prime the classification prefix.
    # Only worthwhile for batches of ~5+ emails; below that the warmup cost
    # exceeds the savings. Skip in dry-run since we can already predict cheap paths.
    if len(emails) >= 5 and not dry_run:
        print("Warming models (loads qwen3:1.7b + qwen3:8b and primes prompt cache)...")
        warmup_models(prime_prefixes=True, verbose=False)
        print()

    # Results are indexed by position in `emails` so we can fill them across phases.
    results: list[TriageResult | None] = [None] * len(emails)

    # ── PHASE 1: Pre-filter (cheap, per-email) ─────────────────────────────
    # Skip already-replied threads and adversarial content BEFORE we spend
    # LLM tokens on classification. Records TriageResult for skipped ones.
    print("─" * 60)
    print("PHASE 1/4: Pre-filter (skip check + input rails)")
    print("─" * 60)

    to_classify: list[tuple[int, EmailRecord]] = []  # (original_index, email)

    for i, email in enumerate(emails):
        sender_display = email.sender_email or email.sender_raw[:40]
        subject_display = (email.subject or "(no subject)")[:50]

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
                    print(f"  [{i+1}/{len(emails)}] SKIP (already {reply_check['source']}) {sender_display}")
                    results[i] = TriageResult(
                        email=email,
                        classification=ClassificationResult(
                            intent="skipped",
                            intent_confidence=1.0,
                            intent_reason=f"Already replied ({reply_check['source']})",
                            skipped=True,
                            skip_reason=reply_check["details"],
                        ),
                    )
                    continue

            # NeMo input rails: check for prompt injection in email body
            try:
                from ocs_guardrails import check_input_rails
                if not check_input_rails(email.body):
                    print(f"  [{i+1}/{len(emails)}] BLOCKED (input rails) {sender_display}")
                    results[i] = TriageResult(
                        email=email,
                        classification=ClassificationResult(
                            intent="blocked",
                            intent_confidence=1.0,
                            intent_reason="Blocked by NeMo input rails (adversarial content detected)",
                            skipped=True,
                            skip_reason="Input rails blocked",
                        ),
                    )
                    continue
            except (ImportError, Exception):
                pass

            # Passed pre-filter -> queue for classification
            to_classify.append((i, email))

        except Exception as e:
            print(f"  [{i+1}/{len(emails)}] ERROR in prefilter: {e}")
            from classify import ClassificationResult as _CR
            results[i] = TriageResult(
                email=email,
                classification=_CR(intent="error", intent_confidence=0.0, intent_reason=str(e)),
                error=str(e),
            )

    print(f"  {len(to_classify)}/{len(emails)} emails passed pre-filter\n")

    # ── PHASE 2: Classify all remaining emails ─────────────────────────────
    # Sequential is fastest here: qwen3:1.7b's prompt prefix stays cached
    # across every call. Any 8b escalations also share the 8b intent prefix.
    print("─" * 60)
    print(f"PHASE 2/4: Classify {len(to_classify)} emails (hybrid 1.7b -> 8b)")
    print("─" * 60)

    for idx, (orig_i, email) in enumerate(to_classify, 1):
        sender_display = email.sender_email or email.sender_raw[:40]
        subject_display = (email.subject or "(no subject)")[:50]
        try:
            classification = classify_email(
                sender=email.sender_raw,
                sender_domain=email.sender_domain,
                subject=email.subject,
                body=email.body,
                is_reply=email.is_reply,
                config=config,
            )
            results[orig_i] = TriageResult(email=email, classification=classification)
            tag = classification.intent
            if classification.intent == "hiring" and classification.is_genuine is not None:
                tag += " (genuine)" if classification.is_genuine else " (spam)"
            print(f"  [{idx}/{len(to_classify)}] {tag:22s} | {sender_display} | {subject_display}")
        except Exception as e:
            from classify import ClassificationResult as _CR
            print(f"  [{idx}/{len(to_classify)}] ERROR: {e}")
            results[orig_i] = TriageResult(
                email=email,
                classification=_CR(intent="error", intent_confidence=0.0, intent_reason=str(e)),
                error=str(e),
            )

    # ── PHASE 3: Generate replies, GROUPED BY TYPE ─────────────────────────
    # Grouping by intent means qwen3:8b sees the same prompt prefix for
    # all N hiring replies in a row, then all M query replies in a row.
    # This maximizes KV cache reuse across the biggest LLM calls.
    #
    # Batch deduplication also happens here: within a batch, only the
    # first email from a given sender_email gets a draft.
    print("\n" + "─" * 60)
    print("PHASE 3/4: Generate drafts (grouped by intent for KV cache reuse)")
    print("─" * 60)

    seen_senders: dict[str, str] = {}
    hiring_onseason: list[TriageResult] = []
    hiring_offbatch: list[TriageResult] = []
    query_replies: list[TriageResult] = []
    notices_to_move: list[TriageResult] = []

    for r in results:
        if r is None or r.classification.skipped:
            continue
        clf = r.classification
        dedup_key = r.email.sender_email.lower().strip()

        # Dedup only applies to intents that generate a reply
        if clf.intent in ("hiring", "query"):
            if dedup_key and dedup_key in seen_senders:
                prev_subj = seen_senders[dedup_key]
                print(f"  DEDUP: {r.email.sender_email} already processed (prev: '{prev_subj[:40]}')")
                continue
            if dedup_key:
                seen_senders[dedup_key] = r.email.subject or ""

        if clf.intent == "hiring" and clf.is_genuine:
            if clf.draft_variant == "hiring_off_batch":
                hiring_offbatch.append(r)
            else:
                hiring_onseason.append(r)
        elif clf.intent == "query":
            query_replies.append(r)
        elif clf.intent == "iitd_notices":
            notices_to_move.append(r)

    print(f"  Buckets: on-season hiring={len(hiring_onseason)} | "
          f"off-batch={len(hiring_offbatch)} | query={len(query_replies)} | "
          f"notices={len(notices_to_move)}\n")

    if not dry_run:
        # 3a. On-season hiring replies (all share the same 8b prompt prefix)
        for idx, r in enumerate(hiring_onseason, 1):
            print(f"  [hiring {idx}/{len(hiring_onseason)}] Generating reply for {r.email.sender_email}")
            try:
                r.draft = generate_hiring_reply(
                    sender_raw=r.email.sender_raw,
                    sender_email=r.email.sender_email,
                    subject=r.email.subject,
                    body=r.email.body,
                    message_id=r.email.message_id,
                    references=r.email.references,
                    date=r.email.date,
                    config=config,
                )
            except Exception as e:
                r.error = f"Hiring reply generation failed: {e}"
                print(f"    ERROR: {e}")

        # 3b. Off-batch hiring replies (different prompt prefix, but shared across bucket)
        for idx, r in enumerate(hiring_offbatch, 1):
            print(f"  [off-batch {idx}/{len(hiring_offbatch)}] Generating clarification for {r.email.sender_email}")
            try:
                r.draft = generate_hiring_off_batch_reply(
                    sender_raw=r.email.sender_raw,
                    sender_email=r.email.sender_email,
                    subject=r.email.subject,
                    body=r.email.body,
                    message_id=r.email.message_id,
                    references=r.email.references,
                    date=r.email.date,
                    config=config,
                )
            except Exception as e:
                r.error = f"Off-batch reply generation failed: {e}"
                print(f"    ERROR: {e}")

        # 3c. Query replies (different prompt prefix, shared across bucket)
        for idx, r in enumerate(query_replies, 1):
            print(f"  [query {idx}/{len(query_replies)}] Generating reply for {r.email.sender_email}")
            try:
                r.draft = generate_query_reply(
                    sender_raw=r.email.sender_raw,
                    sender_email=r.email.sender_email,
                    subject=r.email.subject,
                    body=r.email.body,
                    message_id=r.email.message_id,
                    references=r.email.references,
                    date=r.email.date,
                    config=config,
                )
            except Exception as e:
                r.error = f"Query reply generation failed: {e}"
                print(f"    ERROR: {e}")

    # ── PHASE 4: Persist (I/O — could be parallel but sequential is safe) ───
    print("\n" + "─" * 60)
    print("PHASE 4/4: Save drafts + move notices")
    print("─" * 60)

    if not dry_run:
        drafts_to_save = [r for r in results if r and r.draft is not None]
        for r in drafts_to_save:
            if save_to_file or offline:
                out_path = save_to_file or str(BASE_DIR / "draft_replies.json")
                save_draft_to_file(r.draft, out_path)
                r.draft_saved = True
                print(f"  [file]  saved draft for {r.email.sender_email}")
            else:
                try:
                    saved = save_draft_to_imap(r.draft, config=config)
                    r.draft_saved = saved
                    print(f"  [imap]  {'saved' if saved else 'FAILED'} draft for {r.email.sender_email}")
                except Exception as e:
                    r.error = f"IMAP draft save failed: {e}"
                    print(f"  [imap]  ERROR for {r.email.sender_email}: {e}")
                    save_draft_to_file(r.draft, str(BASE_DIR / "draft_replies_fallback.json"))
                    r.draft_saved = True
                    print(f"  [fallback] saved to local file")

        # Move IITD notices to notices folder
        if not offline:
            try:
                from email_fetcher import move_to_folder
                for r in notices_to_move:
                    try:
                        moved = move_to_folder(r.email.message_id, notices_folder)
                        print(f"  [move]  {'moved' if moved else 'FAILED'} {r.email.sender_email} -> {notices_folder}")
                    except Exception as e:
                        print(f"  [move]  ERROR for {r.email.sender_email}: {e}")
            except (ImportError, AttributeError):
                print(f"  [move]  move_to_folder not available; {len(notices_to_move)} notices need manual move to {notices_folder}")

    # Drop any None slots (shouldn't happen but be defensive)
    results = [r for r in results if r is not None]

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
