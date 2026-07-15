"""
Save draft replies and send emails via IMAP/SMTP.

Two modes:
1. Draft mode: save to IMAP Drafts for manual review
2. Send mode: send directly via SMTP with all threading headers intact
   (guarantees the reply appears in the original thread)
"""

from __future__ import annotations

import imaplib
import os
import smtplib
import ssl
from datetime import datetime, timezone
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid

import yaml
from dotenv import load_dotenv

from draft_reply import DraftReply

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")

IMAP_HOST = os.environ.get("IITD_IMAP_HOST", "mailstore.iitd.ac.in")
IMAP_PORT = int(os.environ.get("IITD_IMAP_PORT", "993"))
IMAP_TIMEOUT = float(os.environ.get("IITD_IMAP_TIMEOUT", "600"))
LOGIN_ID = os.environ.get("IITD_LOGIN", "")
PASSWORD = os.environ.get("IITD_PASSWORD", "")


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def _build_mime_message(draft: DraftReply, from_address: str) -> MIMEText:
    """Build a proper MIME message from a DraftReply."""
    msg = MIMEText(draft.body, "plain", "utf-8")
    msg["From"] = from_address
    msg["To"] = draft.to
    msg["Subject"] = draft.subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="iitd.ac.in")

    if draft.cc:
        msg["Cc"] = draft.cc
    if draft.in_reply_to:
        msg["In-Reply-To"] = draft.in_reply_to
    if draft.references:
        msg["References"] = draft.references

    return msg


def save_draft_to_imap(
    draft: DraftReply,
    *,
    login: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
    config: dict | None = None,
) -> bool:
    """
    Save a DraftReply as an IMAP draft message.

    Appends to the Drafts folder with the \\Draft flag.
    Returns True on success, False on failure.
    """
    if config is None:
        config = _load_config()

    login = login or LOGIN_ID
    password = password or PASSWORD
    host = host or IMAP_HOST
    port = port or IMAP_PORT

    if not login or not password:
        raise ValueError("IMAP credentials not set. Check .env or environment variables.")

    from_address = config.get("from_address", f"{login}@iitd.ac.in")
    drafts_folder = config.get("imap", {}).get("drafts_folder", "Drafts")

    mime_msg = _build_mime_message(draft, from_address)
    raw_message = mime_msg.as_bytes()

    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=IMAP_TIMEOUT)

    try:
        client.login(login, password)

        # Create the folder if it doesn't exist
        try:
            client.select(drafts_folder)
            client.close()
        except imaplib.IMAP4.error:
            client.create(drafts_folder)

        now = imaplib.Time2Internaldate(datetime.now(timezone.utc))

        status, response = client.append(
            drafts_folder,
            "\\Draft",
            now,
            raw_message,
        )

        return status == "OK"

    except imaplib.IMAP4.error as e:
        print(f"IMAP error saving draft: {e}")
        return False
    finally:
        try:
            client.logout()
        except Exception:
            pass


def send_via_smtp(
    draft: DraftReply,
    *,
    login: str | None = None,
    password: str | None = None,
    config: dict | None = None,
) -> bool:
    """
    Send a reply directly via SMTP with all headers intact.

    This guarantees the reply threads correctly in the recipient's inbox
    because In-Reply-To and References headers are preserved exactly.
    Uses IITD's SMTP server (smtp.iitd.ac.in:465 SSL).
    """
    if config is None:
        config = _load_config()

    login = login or LOGIN_ID
    password = password or PASSWORD

    if not login or not password:
        raise ValueError("SMTP credentials not set. Check .env or environment variables.")

    smtp_host = config.get("smtp", {}).get("host", "smtp.iitd.ac.in")
    smtp_port = config.get("smtp", {}).get("port", 465)
    from_address = config.get("from_address", f"{login}@iitd.ac.in")

    mime_msg = _build_mime_message(draft, from_address)

    recipients = [draft.to]
    if draft.cc:
        recipients.extend(addr.strip() for addr in draft.cc.split(",") if addr.strip())

    try:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(smtp_host, smtp_port, context=ctx, timeout=60) as server:
            server.login(login, password)
            server.send_message(mime_msg, from_addr=from_address, to_addrs=recipients)

        # Also save a copy to Sent folder via IMAP
        try:
            _save_to_sent_folder(mime_msg, login, password, config)
        except Exception:
            pass

        return True

    except smtplib.SMTPException as e:
        print(f"SMTP error: {e}")
        return False
    except Exception as e:
        print(f"Send failed: {e}")
        return False


def _save_to_sent_folder(
    mime_msg: MIMEText,
    login: str,
    password: str,
    config: dict,
) -> None:
    """Save a copy of the sent message to the IMAP Sent folder."""
    host = os.environ.get("IITD_IMAP_HOST", "mailstore.iitd.ac.in")
    port = int(os.environ.get("IITD_IMAP_PORT", "993"))

    ctx = ssl.create_default_context()
    client = imaplib.IMAP4_SSL(host, port, ssl_context=ctx, timeout=30)
    try:
        client.login(login, password)
        now = imaplib.Time2Internaldate(datetime.now(timezone.utc))
        for folder in ["Sent", "INBOX.Sent", "Sent Items", "Sent Messages"]:
            try:
                status, _ = client.append(folder, "\\Seen", now, mime_msg.as_bytes())
                if status == "OK":
                    return
            except imaplib.IMAP4.error:
                continue
    finally:
        try:
            client.logout()
        except Exception:
            pass


def save_draft_to_file(
    draft: DraftReply,
    output_path: str,
) -> None:
    """
    Save a DraftReply to a local text file for review.
    Used during prototyping when not connected to the placement mailbox.
    """
    import json

    data = {
        "to": draft.to,
        "subject": draft.subject,
        "cc": draft.cc,
        "in_reply_to": draft.in_reply_to,
        "references": draft.references,
        "reply_type": draft.reply_type,
        "body": draft.body,
    }

    existing = []
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = []

    existing.append(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
