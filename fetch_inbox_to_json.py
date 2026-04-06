#!/usr/bin/env python3
"""
Export IITD inbox to JSON: sender, date, and body.

Note: smtp.iitd.ac.in:465 is for *sending* mail only. Reading the inbox
requires IMAP. IIT Delhi typically uses:
  IMAP: mailstore.iitd.ac.in, port 993 (SSL)
  SMTP: smtp.iitd.ac.in, port 465 (SSL) — not used by this script

Set LOGIN_ID and mypass below, or use env IITD_LOGIN / IITD_PASSWORD.

Run with --test to verify server, credentials, and parsing without writing JSON.
Use --sample (first 5) or --limit N to write a small JSON file for a quick check.

Fetches use batched IMAP FETCH (see --batch-size / IITD_FETCH_BATCH) and stream
to disk via a .tmp file to limit memory. Optional IITD_FETCH_BATCH_SLEEP pauses
between batches if the server rate-limits.
"""

from __future__ import annotations

import argparse
import imaplib
import json
import os
import re
import ssl
import sys
import textwrap
import time
from email.header import decode_header
from email.message import Message
from email import policy
from email.parser import BytesParser

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[misc, assignment]

# --- credentials (edit or override with environment variables) ---
LOGIN_ID = os.environ.get("IITD_LOGIN", "placement")
mypass = os.environ.get("IITD_PASSWORD", "Alternate222%")

IMAP_HOST = os.environ.get("IITD_IMAP_HOST", "mailstore.iitd.ac.in")
IMAP_PORT = int(os.environ.get("IITD_IMAP_PORT", "993"))
IMAP_TIMEOUT = float(os.environ.get("IITD_IMAP_TIMEOUT", "600"))
OUTPUT_PATH = os.environ.get("IITD_EXPORT_JSON", "inbox_export.json")
FETCH_BATCH = int(os.environ.get("IITD_FETCH_BATCH", "25"))
FETCH_BATCH_SLEEP = float(os.environ.get("IITD_FETCH_BATCH_SLEEP", "0"))


def _decode_header_value(value: str | None) -> str:
    if not value:
        return ""
    parts: list[str] = []
    for chunk, charset in decode_header(value):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(chunk)
    return "".join(parts).strip()


def _strip_html(html: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _get_body(msg: Message) -> str:
    if msg.is_multipart():
        plain: str | None = None
        html: str | None = None
        for part in msg.walk():
            disp = (part.get_content_disposition() or "").lower()
            if disp == "attachment":
                continue
            ctype = part.get_content_type()
            if ctype == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    plain = payload.decode(charset, errors="replace")
                    break
            if ctype == "text/html" and html is None:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    html = payload.decode(charset, errors="replace")
        if plain:
            return plain.strip()
        if html:
            return _strip_html(html)
        return ""
    payload = msg.get_payload(decode=True)
    if not payload:
        return ""
    charset = msg.get_content_charset() or "utf-8"
    raw = payload.decode(charset, errors="replace")
    if msg.get_content_type() == "text/html":
        return _strip_html(raw)
    return raw.strip()


def _imap_sequence_batches(seq: list[int], max_batch: int) -> list[tuple[int, int]]:
    """Split sorted sequence numbers into consecutive ranges, each at most max_batch long."""
    if not seq or max_batch < 1:
        return []
    seq = sorted(set(seq))
    batches: list[tuple[int, int]] = []
    i = 0
    n = len(seq)
    while i < n:
        start = seq[i]
        prev = start
        count = 1
        i += 1
        while i < n and count < max_batch and seq[i] == prev + 1:
            prev = seq[i]
            count += 1
            i += 1
        batches.append((start, prev))
    return batches


def _sequence_set(a: int, b: int) -> str:
    return str(a) if a == b else f"{a}:{b}"


def _rfc822_literals_from_fetch(msg_data: list | None) -> list[bytes]:
    """Extract full message bytes from imaplib FETCH untagged response list."""
    if not msg_data:
        return []
    out: list[bytes] = []
    for item in msg_data:
        if isinstance(item, tuple) and len(item) >= 2:
            payload = item[1]
            if isinstance(payload, (bytes, bytearray)) and len(payload) > 0:
                out.append(bytes(payload))
    return out


def _fetch_one_rfc822(client: imaplib.IMAP4_SSL, seq_num: int) -> bytes | None:
    st, msg_data = client.fetch(str(seq_num), "(RFC822)")
    if st != "OK" or not msg_data:
        return None
    lit = _rfc822_literals_from_fetch(msg_data)
    return lit[0] if lit else None


def _fetch_batch_rfc822(
    client: imaplib.IMAP4_SSL,
    start: int,
    end: int,
) -> list[bytes]:
    """One IMAP FETCH for a consecutive sequence range; fewer round-trips than one-by-one."""
    spec = _sequence_set(start, end)
    st, msg_data = client.fetch(spec, "(RFC822)")
    if st != "OK" or not msg_data:
        return []
    literals = _rfc822_literals_from_fetch(msg_data)
    expected = end - start + 1
    if len(literals) == expected:
        return literals
    # Rare: server/imparse mismatch — fall back per message
    out: list[bytes] = []
    for sn in range(start, end + 1):
        raw = _fetch_one_rfc822(client, sn)
        if raw is not None:
            out.append(raw)
    return out


def _write_json_array_record(f, rec: dict[str, str], *, first: bool) -> None:
    block = json.dumps(rec, ensure_ascii=False, indent=2)
    indented = textwrap.indent(block, "  ")
    if first:
        f.write("[\n")
        f.write(indented)
        f.write("\n")
    else:
        f.write(",\n")
        f.write(indented)
        f.write("\n")
    f.flush()


def export_inbox_to_json(
    output_path: str,
    limit: int | None = None,
    *,
    show_progress: bool = True,
    batch_size: int = FETCH_BATCH,
    batch_sleep: float = FETCH_BATCH_SLEEP,
) -> int:
    """
    Fetch inbox in IMAP batches (fewer commands than one message per FETCH),
    stream each parsed message to JSON on disk (low memory), return count written.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    tmp_path = output_path + ".tmp"
    client: imaplib.IMAP4_SSL | None = None
    count = 0
    try:
        ctx = ssl.create_default_context()
        client = imaplib.IMAP4_SSL(
            IMAP_HOST,
            IMAP_PORT,
            ssl_context=ctx,
            timeout=IMAP_TIMEOUT,
        )
        client.login(LOGIN_ID, mypass)
        client.select("INBOX", readonly=True)
        status, data = client.search(None, "ALL")
        if status != "OK" or not data or not data[0]:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write("[]\n")
            os.replace(tmp_path, output_path)
            return 0

        ids_b = data[0].split()
        if limit is not None:
            ids_b = ids_b[:limit]
        seq_nums = [int(x) for x in ids_b]
        batches = _imap_sequence_batches(seq_nums, batch_size)
        total_msgs = len(seq_nums)

        pbar = None
        if show_progress and total_msgs > 0:
            if tqdm is not None:
                pbar = tqdm(
                    total=total_msgs,
                    unit="msg",
                    desc="Fetching inbox",
                    file=sys.stderr,
                    mininterval=0.2,
                )
            else:
                step = max(1, total_msgs // 100)

        first_record = True
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                for bi, (lo, hi) in enumerate(batches):
                    assert client is not None
                    raws = _fetch_batch_rfc822(client, lo, hi)
                    for raw in raws:
                        msg = BytesParser(policy=policy.default).parsebytes(raw)
                        sender = _decode_header_value(msg.get("From"))
                        date = _decode_header_value(msg.get("Date"))
                        body = _get_body(msg)
                        _write_json_array_record(
                            f,
                            {"from": sender, "date": date, "body": body},
                            first=first_record,
                        )
                        first_record = False
                        count += 1
                        if pbar is not None:
                            pbar.update(1)
                        elif show_progress and tqdm is None:
                            if count == 1 or count == total_msgs or count % step == 0:
                                pct = 100.0 * count / total_msgs
                                print(
                                    f"\rFetching inbox {count}/{total_msgs} ({pct:.0f}%)",
                                    end="",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    if batch_sleep > 0 and bi < len(batches) - 1:
                        time.sleep(batch_sleep)

                if show_progress and tqdm is None and total_msgs > 0:
                    print(file=sys.stderr)

                if first_record:
                    f.write("[]\n")
                else:
                    f.write("]\n")
                    f.flush()

            os.replace(tmp_path, output_path)
        finally:
            if pbar is not None:
                pbar.close()

        return count
    except BaseException:
        if os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    finally:
        if client is not None:
            try:
                client.logout()
            except Exception:
                pass


def run_test() -> int:
    """Connect, log in, open INBOX, report counts; optionally parse one message."""
    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(
        IMAP_HOST,
        IMAP_PORT,
        ssl_context=ctx,
        timeout=IMAP_TIMEOUT,
    )
    try:
        client.login(LOGIN_ID, mypass)
        typ, data = client.select("INBOX", readonly=True)
        if typ != "OK":
            print(f"FAIL: SELECT INBOX: {typ} {data}", file=sys.stderr)
            return 1
        try:
            n = int(data[0]) if data and data[0] not in (None, b"") else 0
        except (TypeError, ValueError):
            n = 0
        print(f"OK: TLS + login as {LOGIN_ID!r} on {IMAP_HOST}:{IMAP_PORT}")
        print(f"OK: INBOX selected; {n} message(s) reported by server")

        st, search_data = client.search(None, "ALL")
        if st != "OK" or not search_data or not search_data[0]:
            print("OK: no messages to sample-parse (empty search result).")
            return 0
        ids = search_data[0].split()
        last_id = ids[-1]
        st, msg_data = client.fetch(last_id, "(RFC822)")
        if st != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
            print("FAIL: could not FETCH a sample message.", file=sys.stderr)
            return 1
        raw = msg_data[0][1]
        if not isinstance(raw, (bytes, bytearray)):
            print("FAIL: unexpected FETCH payload type.", file=sys.stderr)
            return 1
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        sender = _decode_header_value(msg.get("From"))
        date = _decode_header_value(msg.get("Date"))
        body = _get_body(msg)
        preview = body[:240] + ("…" if len(body) > 240 else "")
        print("OK: sample parse (latest message by sequence):")
        print(f"  from: {sender!r}")
        print(f"  date: {date!r}")
        print(f"  body preview ({len(body)} chars): {preview!r}")
        return 0
    except imaplib.IMAP4.error as e:
        print(f"FAIL: IMAP error: {e}", file=sys.stderr)
        return 1
    finally:
        try:
            client.logout()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Export IITD IMAP inbox to JSON.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Only verify connection, login, INBOX, and parse one sample message.",
    )
    cap = parser.add_mutually_exclusive_group()
    cap.add_argument(
        "--sample",
        action="store_true",
        help="Export only the first 5 messages (same JSON shape as full export).",
    )
    cap.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="Export only the first N messages (by IMAP sequence order).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the fetch progress bar (useful for logs or piping stderr).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        metavar="N",
        default=FETCH_BATCH,
        help=(
            "Messages per IMAP FETCH (consecutive sequence range). "
            "Larger = fewer round-trips (default from IITD_FETCH_BATCH or 25)."
        ),
    )
    parser.add_argument(
        "--batch-sleep",
        type=float,
        metavar="SEC",
        default=FETCH_BATCH_SLEEP,
        help="Optional pause between batches if the server rate-limits (default 0).",
    )
    args = parser.parse_args()
    if args.test:
        if args.sample or args.limit is not None:
            parser.error("--test cannot be combined with --sample or --limit")
        raise SystemExit(run_test())

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.batch_sleep < 0:
        parser.error("--batch-sleep must be >= 0")

    lim: int | None = 5 if args.sample else args.limit
    n = export_inbox_to_json(
        OUTPUT_PATH,
        limit=lim,
        show_progress=not args.no_progress,
        batch_size=args.batch_size,
        batch_sleep=args.batch_sleep,
    )
    suffix = f" (limited to {lim})" if lim is not None else ""
    print(f"Wrote {n} message(s){suffix} to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
