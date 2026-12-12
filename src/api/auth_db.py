"""
SQLite persistence for NeuroVision AI authentication, server-side sessions,
and user-scoped MRI scan analysis history.
"""

import json
import sqlite3
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SESSION_TTL_HOURS = 24 * 7


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Dict[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return {"salt": salt.hex(), "hash": digest.hex()}


class AuthDatabase:
    """Manages users, opaque session tokens, and per-user MRI scan results."""

    def __init__(self, db_path: Path, legacy_users_json: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.legacy_users_json = Path(legacy_users_json) if legacy_users_json else None
        self._initialized_path: Optional[Path] = None
        self.ensure_initialized()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def ensure_initialized(self) -> None:
        if self._initialized_path == self.db_path and self.db_path.is_file():
            return
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    username_lower TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scan_runs (
                    analysis_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    is_valid_mri INTEGER NOT NULL,
                    is_tumor INTEGER NOT NULL,
                    predicted_subtype TEXT NOT NULL,
                    confidence_percent REAL NOT NULL,
                    volume_cm3 REAL NOT NULL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY (analysis_id, user_id)
                );
                """
            )
            self._seed_or_migrate_users(conn)
        self._initialized_path = self.db_path

    def _seed_or_migrate_users(self, conn: sqlite3.Connection) -> None:
        now_iso = _now_utc().isoformat()
        # Migrate legacy users.json if it exists
        if self.legacy_users_json and self.legacy_users_json.is_file():
            try:
                raw = json.loads(self.legacy_users_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key, u in raw.items():
                        uname = str(u.get("username") or key).strip()
                        email = str(u.get("email") or f"{uname}@neurovision.ai").strip().lower()
                        salt = u.get("salt")
                        pw_hash = u.get("hash")
                        if uname and salt and pw_hash:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO users
                                    (username, username_lower, email, salt, password_hash, created_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (uname, uname.lower(), email, salt, pw_hash, now_iso),
                            )
            except Exception:
                pass

        # Ensure default demo researcher account exists
        existing = conn.execute(
            "SELECT id FROM users WHERE username_lower = ?", ("admin",)
        ).fetchone()
        if not existing:
            pw = _hash_password("neurovision")
            conn.execute(
                """
                INSERT INTO users (username, username_lower, email, salt, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("admin", "admin", "admin@neurovision.ai", pw["salt"], pw["hash"], now_iso),
            )

    def register_user(self, username: str, email: str, password: str) -> Dict[str, Any]:
        self.ensure_initialized()
        uname = username.strip()
        mail = email.strip().lower()
        pw = _hash_password(password)
        now_iso = _now_utc().isoformat()

        with self._connect() as conn:
            dup_name = conn.execute(
                "SELECT id FROM users WHERE username_lower = ?", (uname.lower(),)
            ).fetchone()
            if dup_name:
                raise ValueError("Username already exists.")

            dup_mail = conn.execute(
                "SELECT id FROM users WHERE email = ?", (mail,)
            ).fetchone()
            if dup_mail:
                raise ValueError("An account with this email already exists.")

            cur = conn.execute(
                """
                INSERT INTO users (username, username_lower, email, salt, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uname, uname.lower(), mail, pw["salt"], pw["hash"], now_iso),
            )
            user_id = cur.lastrowid

        token = self.create_session(user_id)
        return {
            "id": user_id,
            "username": uname,
            "email": mail,
            "token": token,
        }

    def authenticate_user(self, identifier: str, password: str) -> Optional[Dict[str, Any]]:
        self.ensure_initialized()
        key = identifier.strip().lower()
        if not key or not password:
            return None

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, salt, password_hash
                FROM users
                WHERE username_lower = ? OR email = ?
                """,
                (key, key),
            ).fetchone()
            if not row:
                return None

            candidate = _hash_password(password, salt_hex=row["salt"])
            if not secrets.compare_digest(candidate["hash"], row["password_hash"]):
                return None

        token = self.create_session(row["id"])
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "token": token,
        }

    def create_session(self, user_id: int) -> str:
        self.ensure_initialized()
        token = secrets.token_urlsafe(32)
        now = _now_utc()
        exp = now + timedelta(hours=SESSION_TTL_HOURS)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, now.isoformat(), exp.isoformat()),
            )
        return token

    def get_user_by_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.email, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if not row:
                return None

            if datetime.fromisoformat(row["expires_at"]) <= _now_utc():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None

            return {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"],
            }

    def revoke_session(self, token: Optional[str]) -> None:
        if not token:
            return
        self.ensure_initialized()
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def save_scan_run(self, user_id: int, result: Dict[str, Any]) -> None:
        self.ensure_initialized()
        triage = result.get("triage") or {}
        cls_info = result.get("classification") or {}
        vol = result.get("volumetry") or {}
        created_ms = int(_now_utc().timestamp() * 1000)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scan_runs (
                    analysis_id, user_id, created_at, filename,
                    is_valid_mri, is_tumor, predicted_subtype,
                    confidence_percent, volume_cm3, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(result.get("analysis_id", "")),
                    user_id,
                    created_ms,
                    str(result.get("filename", "scan.png")),
                    1 if result.get("is_valid_mri", True) else 0,
                    1 if triage.get("is_tumor_present") else 0,
                    str(
                        cls_info.get("predicted_subtype")
                        or result.get("tumor_detection_result")
                        or "Unknown"
                    ),
                    float(triage.get("confidence_percent") or 0.0),
                    float(vol.get("volume_cm3") or 0.0),
                    json.dumps(result),
                ),
            )

    def list_user_runs(self, user_id: int, limit: int = 30) -> List[Dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, created_at, filename, is_valid_mri,
                       is_tumor, predicted_subtype, confidence_percent, volume_cm3
                FROM scan_runs
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["analysis_id"],
                    "timestamp": r["created_at"],
                    "filename": r["filename"],
                    "valid": bool(r["is_valid_mri"]),
                    "isTumor": bool(r["is_tumor"]),
                    "subtype": r["predicted_subtype"],
                    "confidence": r["confidence_percent"],
                    "volumeCm3": r["volume_cm3"],
                }
                for r in rows
            ]

    def get_user_run_detail(self, user_id: int, analysis_id: str) -> Optional[Dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM scan_runs WHERE user_id = ? AND analysis_id = ?",
                (user_id, analysis_id),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["result_json"])

    def clear_user_runs(self, user_id: int) -> None:
        self.ensure_initialized()
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_runs WHERE user_id = ?", (user_id,))
