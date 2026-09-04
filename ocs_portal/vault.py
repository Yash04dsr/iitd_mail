"""Process-memory secrets. Nothing here is flushed to disk.

A Fernet key is created when the portal process starts and dies with it.
OCS JWTs and mail passwords live only as ciphertext in RAM for this process.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


@dataclass
class MailSecret:
    login: str
    expires_at: float


class SecretVault:
    def __init__(self) -> None:
        self._fernet = Fernet(Fernet.generate_key())
        self._lock = threading.Lock()
        self._ocs: bytes | None = None
        self._ocs_set_at: float | None = None
        self._mail: dict[str, tuple[bytes, MailSecret]] = {}

    def put_ocs_token(self, token: str) -> None:
        raw = token.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        with self._lock:
            self._ocs = self._fernet.encrypt(raw.encode("utf-8"))
            self._ocs_set_at = time.time()

    def get_ocs_token(self) -> str | None:
        with self._lock:
            if not self._ocs:
                return None
            try:
                return self._fernet.decrypt(self._ocs).decode("utf-8")
            except InvalidToken:
                return None

    def clear_ocs_token(self) -> None:
        with self._lock:
            self._ocs = None
            self._ocs_set_at = None

    def ocs_status(self) -> dict:
        token = self.get_ocs_token()
        if not token:
            return {"present": False, "label": "No token in memory", "expired": True}
        exp = _jwt_exp(token)
        now = time.time()
        expired = bool(exp and now >= exp)
        remaining = int(exp - now) if exp else None
        return {
            "present": True,
            "expired": expired,
            "expires_in_sec": remaining,
            "label": "Expired" if expired else (f"Live · ~{remaining // 60} min left" if remaining else "Live"),
        }

    def put_ocs_login(self, session_id: str, username: str, password: str, ttl_sec: int) -> None:
        blob = self._fernet.encrypt(password.encode("utf-8"))
        meta = MailSecret(login=username.strip(), expires_at=time.time() + ttl_sec)
        with self._lock:
            self._mail[f"ocs:{session_id}"] = (blob, meta)

    def get_ocs_login(self, session_id: str) -> tuple[str, str] | None:
        return self.get_mail_password(f"ocs:{session_id}")

    def put_mail_password(self, session_id: str, login: str, password: str, ttl_sec: int) -> None:
        blob = self._fernet.encrypt(password.encode("utf-8"))
        meta = MailSecret(login=login.strip(), expires_at=time.time() + ttl_sec)
        with self._lock:
            self._mail[session_id] = (blob, meta)

    def get_mail_password(self, session_id: str) -> tuple[str, str] | None:
        with self._lock:
            item = self._mail.get(session_id)
            if not item:
                return None
            blob, meta = item
            if time.time() >= meta.expires_at:
                self._mail.pop(session_id, None)
                return None
            try:
                password = self._fernet.decrypt(blob).decode("utf-8")
            except InvalidToken:
                return None
            return meta.login, password

    def clear_mail_password(self, session_id: str) -> None:
        with self._lock:
            self._mail.pop(session_id, None)

    def purge_expired(self) -> None:
        now = time.time()
        with self._lock:
            dead = [k for k, (_, meta) in self._mail.items() if now >= meta.expires_at]
            for key in dead:
                self._mail.pop(key, None)


def wrap_machine(secret_key: bytes, plaintext: str) -> str:
    """Encrypt a shared secret with the portal process key (survives restart)."""
    fernet = Fernet(_machine_key(secret_key))
    return fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")


def unwrap_machine(secret_key: bytes, blob: str | None) -> str | None:
    if not blob:
        return None
    try:
        fernet = Fernet(_machine_key(secret_key))
        return fernet.decrypt(blob.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def _machine_key(secret_key: bytes) -> bytes:
    raw = secret_key if isinstance(secret_key, (bytes, bytearray)) else str(secret_key).encode("utf-8")
    return urlsafe_b64encode(hashlib.sha256(raw).digest())


def wrap_secret(portal_password: str, plaintext: str) -> dict[str, str]:
    """Encrypt a secret with a key derived from the portal password."""
    salt = os.urandom(16)
    fernet = Fernet(_password_key(portal_password, salt))
    return {
        "salt": urlsafe_b64encode(salt).decode("ascii"),
        "blob": fernet.encrypt(plaintext.encode("utf-8")).decode("ascii"),
    }


def unwrap_secret(portal_password: str, wrapped: dict[str, str] | None) -> str | None:
    if not wrapped or not wrapped.get("salt") or not wrapped.get("blob"):
        return None
    try:
        salt = urlsafe_b64decode(wrapped["salt"])
        fernet = Fernet(_password_key(portal_password, salt))
        return fernet.decrypt(wrapped["blob"].encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def _password_key(portal_password: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=400_000)
    return urlsafe_b64encode(kdf.derive(portal_password.encode("utf-8")))


def _jwt_exp(token: str) -> float | None:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return None
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        data = json.loads(urlsafe_b64decode(payload))
        exp = data.get("exp")
        return float(exp) if exp else None
    except Exception:
        return None
