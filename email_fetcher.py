"""
Fetch recent emails from IITD IMAP inbox with enriched metadata.

Captures subject, message-id, in-reply-to, references, to/cc for
thread detection and classification. Supports date-range filtering.
"""

from __future__ import annotations

import imaplib
import os
import re
import ssl
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from email import policy
from email.header import decode_header
from email.message import Message
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

IMAP_HOST = os.environ.get("IITD_IMAP_HOST", "mailstore.iitd.ac.in")
IMAP_PORT = int(os.environ.get("IITD_IMAP_PORT", "993"))
IMAP_TIMEOUT = float(os.environ.get("IITD_IMAP_TIMEOUT", "600"))
LOGIN_ID = os.environ.get("IITD_LOGIN", "")
PASSWORD = os.environ.get("IITD_PASSWORD", "")


@dataclass
class EmailRecord:
    message_id: str = ""
    subject: str = ""
    sender_name: str = ""
    sender_email: str = ""
    sender_domain: str = ""
    sender_raw: str = ""
    to: str = ""
    cc: str = ""
    date: str = ""
    date_parsed: Optional[datetime] = field(default=None, repr=False)
    body: str = ""
    in_reply_to: str = ""
    references: list[str] = field(default_factory=list)
    is_reply: bool = False
    has_thread: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["date_parsed"]:
            d["date_parsed"] = d["date_parsed"].isoformat()
        return d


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


def _extract_domain(email_addr: str) -> str:
    if "@" in email_addr:
        return email_addr.split("@", 1)[1].lower().strip()
    return ""


def _parse_references(value: str | None) -> list[str]:
    if not value:
        return []
    return re.findall(r"<[^>]+>", value)


def parse_email(raw: bytes) -> EmailRecord:
    """Parse raw RFC822 bytes into an enriched EmailRecord."""
    msg = BytesParser(policy=policy.default).parsebytes(raw)

    sender_raw = _decode_header_value(msg.get("From"))
    sender_name, sender_email = parseaddr(sender_raw)
    sender_name = sender_name or sender_email.split("@")[0] if sender_email else ""

    subject = _decode_header_value(msg.get("Subject"))
    date_str = _decode_header_value(msg.get("Date"))
    message_id = _decode_header_value(msg.get("Message-ID"))
    in_reply_to = _decode_header_value(msg.get("In-Reply-To"))
    references = _parse_references(msg.get("References"))
    to = _decode_header_value(msg.get("To"))
    cc = _decode_header_value(msg.get("Cc"))
    body = _get_body(msg)

    date_parsed = None
    try:
        date_parsed = parsedate_to_datetime(date_str)
    except Exception:
        pass

    is_reply = bool(in_reply_to) or subject.lower().startswith("re:")
    has_thread = bool(references) or bool(in_reply_to)

    return EmailRecord(
        message_id=message_id,
        subject=subject,
        sender_name=sender_name,
        sender_email=sender_email.lower(),
        sender_domain=_extract_domain(sender_email),
        sender_raw=sender_raw,
        to=to,
        cc=cc,
        date=date_str,
        date_parsed=date_parsed,
        body=body,
        in_reply_to=in_reply_to,
        references=references,
        is_reply=is_reply,
        has_thread=has_thread,
    )


def _imap_date_string(dt: datetime) -> str:
    """Format datetime for IMAP SINCE search (e.g. '15-Jul-2026')."""
    return dt.strftime("%d-%b-%Y")


def fetch_recent_emails(
    hours: int = 24,
    *,
    login: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
    folder: str = "INBOX",
) -> list[EmailRecord]:
    """
    Fetch emails from the last `hours` hours via IMAP.
    Returns enriched EmailRecord objects sorted newest-first.
    """
    login = login or LOGIN_ID
    password = password or PASSWORD
    host = host or IMAP_HOST
    port = port or IMAP_PORT

    if not login or not password:
        raise ValueError("IMAP credentials not set. Check .env or environment variables.")

    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=IMAP_TIMEOUT)

    try:
        client.login(login, password)
        client.select(folder, readonly=True)

        since_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
        since_str = _imap_date_string(since_dt)
        status, data = client.search(None, f'(SINCE "{since_str}")')

        if status != "OK" or not data or not data[0]:
            return []

        ids = data[0].split()
        records: list[EmailRecord] = []

        for msg_id in ids:
            st, msg_data = client.fetch(msg_id, "(RFC822)")
            if st != "OK" or not msg_data:
                continue
            for item in msg_data:
                if isinstance(item, tuple) and len(item) >= 2:
                    raw = item[1]
                    if isinstance(raw, (bytes, bytearray)):
                        record = parse_email(bytes(raw))
                        records.append(record)
                        break

        records.sort(key=lambda r: r.date_parsed or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return records

    finally:
        try:
            client.logout()
        except Exception:
            pass


def list_imap_folders(
    *,
    login: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> list[str]:
    """List all IMAP folders available on the server."""
    login = login or LOGIN_ID
    password = password or PASSWORD
    host = host or IMAP_HOST
    port = port or IMAP_PORT

    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=IMAP_TIMEOUT)
    try:
        client.login(login, password)
        status, folders = client.list()
        if status != "OK" or not folders:
            return []
        result = []
        for f in folders:
            if isinstance(f, bytes):
                decoded = f.decode("utf-8", errors="replace")
                match = re.search(r'"([^"]*)"$|(\S+)$', decoded)
                if match:
                    result.append(match.group(1) or match.group(2))
        return result
    finally:
        try:
            client.logout()
        except Exception:
            pass


def is_already_replied(
    message_id: str,
    sender_email: str = "",
    subject: str = "",
    *,
    sent_folder: str = "Sent",
    drafts_folder: str = "OCS-Triage-Drafts",
    login: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
    days_back: int = 7,
) -> dict:
    """Check if an email has already been replied to by searching Sent and Drafts folders.

    Returns {"replied": bool, "source": "sent"/"draft"/None, "details": str}
    """
    login = login or LOGIN_ID
    password = password or PASSWORD
    host = host or IMAP_HOST
    port = port or IMAP_PORT

    if not login or not password or not message_id:
        return {"replied": False, "source": None, "details": "missing credentials or message_id"}

    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=IMAP_TIMEOUT)

    try:
        client.login(login, password)

        since_dt = datetime.now(timezone.utc) - timedelta(days=days_back)
        since_str = _imap_date_string(since_dt)

        for folder, label in [(sent_folder, "sent"), (drafts_folder, "draft")]:
            try:
                status, _ = client.select(folder, readonly=True)
                if status != "OK":
                    continue
            except imaplib.IMAP4.error:
                continue

            # Primary check: In-Reply-To matches the incoming Message-ID
            clean_id = message_id.strip("<>")
            status, data = client.search(
                None, f'(SINCE "{since_str}" HEADER "In-Reply-To" "{clean_id}")'
            )
            if status == "OK" and data and data[0] and data[0].strip():
                return {
                    "replied": True,
                    "source": label,
                    "details": f"Found in {folder}: In-Reply-To matches {message_id}",
                }

            # Secondary check: References contains the incoming Message-ID
            status, data = client.search(
                None, f'(SINCE "{since_str}" HEADER "References" "{clean_id}")'
            )
            if status == "OK" and data and data[0] and data[0].strip():
                return {
                    "replied": True,
                    "source": label,
                    "details": f"Found in {folder}: References contains {message_id}",
                }

        return {"replied": False, "source": None, "details": "No matching reply found"}

    finally:
        try:
            client.logout()
        except Exception:
            pass
