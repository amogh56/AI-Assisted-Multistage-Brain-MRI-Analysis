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
                    role TEXT NOT NULL DEFAULT 'researcher',
                    is_active INTEGER NOT NULL DEFAULT 1,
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

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_username TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._migrate_users_columns(conn)
            self._seed_or_migrate_users(conn)
        self._initialized_path = self.db_path

    def _migrate_users_columns(self, conn: sqlite3.Connection) -> None:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "role" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'researcher'")
        if "is_active" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        conn.execute("UPDATE users SET role = 'admin', is_active = 1 WHERE username_lower IN ('admin', 'amyaa')")

    def _log_audit(self, conn: sqlite3.Connection, actor: str, action: str, target: str = "", detail: str = "") -> None:
        conn.execute(
            "INSERT INTO audit_logs (actor_username, action, target, detail, created_at) VALUES (?, ?, ?, ?, ?)",
            (actor, action, target, detail, _now_utc().isoformat()),
        )

    def log_audit(self, actor_username: str, action: str, target: str = "", detail: str = "") -> None:
        self.ensure_initialized()
        with self._connect() as conn:
            self._log_audit(conn, actor_username, action, target, detail)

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

        # Ensure default admin account exists with admin role
        existing = conn.execute(
            "SELECT id, role FROM users WHERE username_lower = ?", ("admin",)
        ).fetchone()
        if not existing:
            pw = _hash_password("neurovision")
            conn.execute(
                """
                INSERT INTO users (username, username_lower, email, salt, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("admin", "admin", "admin@neurovision.ai", pw["salt"], pw["hash"], "admin", 1, now_iso),
            )
        elif existing["role"] != "admin":
            conn.execute("UPDATE users SET role = 'admin', is_active = 1 WHERE id = ?", (existing["id"],))

    def register_user(self, username: str, email: str, password: str, role: str = "researcher") -> Dict[str, Any]:
        self.ensure_initialized()
        uname = username.strip()
        mail = email.strip().lower()
        clean_role = role if role in ("admin", "researcher") else "researcher"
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
                INSERT INTO users (username, username_lower, email, salt, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (uname, uname.lower(), mail, pw["salt"], pw["hash"], clean_role, now_iso),
            )
            user_id = cur.lastrowid
            self._log_audit(conn, uname, "USER_REGISTER", uname, f"Registered as {clean_role}")

        token = self.create_session(user_id)
        return {
            "id": user_id,
            "username": uname,
            "email": mail,
            "role": clean_role,
            "is_active": True,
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
                SELECT id, username, email, salt, password_hash, role, is_active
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

            if not row["is_active"]:
                raise PermissionError("This account has been disabled by an administrator.")

            self._log_audit(conn, row["username"], "USER_LOGIN", row["username"], f"Signed in ({row['role']})")

        token = self.create_session(row["id"])
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "is_active": bool(row["is_active"]),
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
                SELECT u.id, u.username, u.email, u.role, u.is_active, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if not row:
                return None

            if not row["is_active"] or datetime.fromisoformat(row["expires_at"]) <= _now_utc():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None

            return {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"],
                "role": row["role"],
                "is_active": bool(row["is_active"]),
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

    # ==========================================
    # Admin Analytics, User Management & Audit
    # ==========================================
    def get_admin_overview(self) -> Dict[str, Any]:
        self.ensure_initialized()
        now_iso = _now_utc().isoformat()
        with self._connect() as conn:
            u_counts = conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END) AS active, "
                "SUM(CASE WHEN role = 'admin' THEN 1 ELSE 0 END) AS admins FROM users"
            ).fetchone()
            s_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM sessions WHERE expires_at > ?", (now_iso,)
            ).fetchone()
            r_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    SUM(CASE WHEN is_valid_mri = 0 THEN 1 ELSE 0 END) AS rejected_scans,
                    SUM(CASE WHEN is_valid_mri = 1 AND is_tumor = 1 THEN 1 ELSE 0 END) AS tumor_scans,
                    SUM(CASE WHEN is_valid_mri = 1 AND is_tumor = 0 THEN 1 ELSE 0 END) AS healthy_scans,
                    AVG(CASE WHEN is_valid_mri = 1 THEN confidence_percent END) AS avg_confidence,
                    AVG(CASE WHEN is_valid_mri = 1 AND is_tumor = 1 THEN volume_cm3 END) AS avg_tumor_volume
                FROM scan_runs
                """
            ).fetchone()
            subtype_rows = conn.execute(
                """
                SELECT predicted_subtype AS subtype, COUNT(*) AS count
                FROM scan_runs
                GROUP BY predicted_subtype
                ORDER BY count DESC
                """
            ).fetchall()

        return {
            "users": {
                "total": int(u_counts["total"] or 0),
                "active": int(u_counts["active"] or 0),
                "admins": int(u_counts["admins"] or 0),
                "active_sessions": int(s_count["cnt"] or 0),
            },
            "scans": {
                "total": int(r_stats["total_scans"] or 0),
                "tumor_detected": int(r_stats["tumor_scans"] or 0),
                "healthy": int(r_stats["healthy_scans"] or 0),
                "rejected_non_mri": int(r_stats["rejected_scans"] or 0),
                "avg_confidence": round(float(r_stats["avg_confidence"] or 0.0), 1),
                "avg_tumor_volume_cm3": round(float(r_stats["avg_tumor_volume"] or 0.0), 3),
            },
            "subtypes": [
                {"subtype": row["subtype"], "count": int(row["count"])} for row in subtype_rows
            ],
        }

    def list_all_users(self) -> List[Dict[str, Any]]:
        self.ensure_initialized()
        now_iso = _now_utc().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    u.id, u.username, u.email, u.role, u.is_active, u.created_at,
                    (SELECT COUNT(*) FROM scan_runs sr WHERE sr.user_id = u.id) AS scan_count,
                    (SELECT COUNT(*) FROM sessions s WHERE s.user_id = u.id AND s.expires_at > ?) AS active_sessions
                FROM users u
                ORDER BY u.id ASC
                """,
                (now_iso,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "username": r["username"],
                    "email": r["email"],
                    "role": r["role"],
                    "is_active": bool(r["is_active"]),
                    "created_at": r["created_at"],
                    "scan_count": int(r["scan_count"] or 0),
                    "active_sessions": int(r["active_sessions"] or 0),
                }
                for r in rows
            ]

    def create_user_admin(
        self, actor_username: str, username: str, email: str, password: str, role: str = "researcher"
    ) -> Dict[str, Any]:
        created = self.register_user(username=username, email=email, password=password, role=role)
        self.log_audit(actor_username, "ADMIN_CREATE_USER", created["username"], f"Created {created['role']} account")
        return {k: v for k, v in created.items() if k != "token"}

    def update_user_admin(
        self,
        target_user_id: int,
        actor: Dict[str, Any],
        role: Optional[str] = None,
        is_active: Optional[bool] = None,
        new_password: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, role, is_active FROM users WHERE id = ?",
                (target_user_id,),
            ).fetchone()
            if not row:
                raise LookupError("User not found.")

            updates = []
            params: List[Any] = []
            notes = []

            if role is not None:
                if role not in ("admin", "researcher"):
                    raise ValueError("Role must be 'admin' or 'researcher'.")
                if target_user_id == actor["id"] and role != "admin":
                    raise ValueError("You cannot remove your own admin role.")
                updates.append("role = ?")
                params.append(role)
                notes.append(f"role={role}")

            if is_active is not None:
                if target_user_id == actor["id"] and not is_active:
                    raise ValueError("You cannot disable your own active admin account.")
                updates.append("is_active = ?")
                params.append(1 if is_active else 0)
                notes.append("active" if is_active else "disabled")
                if not is_active:
                    conn.execute("DELETE FROM sessions WHERE user_id = ?", (target_user_id,))

            if new_password is not None and new_password != "":
                if len(new_password) < 4:
                    raise ValueError("New password must be at least 4 characters.")
                pw = _hash_password(new_password)
                updates.extend(["salt = ?", "password_hash = ?"])
                params.extend([pw["salt"], pw["hash"]])
                notes.append("password_reset")

            if updates:
                params.append(target_user_id)
                conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", tuple(params))
                self._log_audit(conn, actor["username"], "ADMIN_UPDATE_USER", row["username"], ", ".join(notes))

            updated = conn.execute(
                "SELECT id, username, email, role, is_active, created_at FROM users WHERE id = ?",
                (target_user_id,),
            ).fetchone()
            return {
                "id": updated["id"],
                "username": updated["username"],
                "email": updated["email"],
                "role": updated["role"],
                "is_active": bool(updated["is_active"]),
                "created_at": updated["created_at"],
            }

    def delete_user_admin(self, target_user_id: int, actor: Dict[str, Any]) -> None:
        self.ensure_initialized()
        if target_user_id == actor["id"]:
            raise ValueError("You cannot delete your own active admin account.")
        with self._connect() as conn:
            row = conn.execute("SELECT username FROM users WHERE id = ?", (target_user_id,)).fetchone()
            if not row:
                raise LookupError("User not found.")
            conn.execute("DELETE FROM users WHERE id = ?", (target_user_id,))
            self._log_audit(conn, actor["username"], "ADMIN_DELETE_USER", row["username"], "Deleted user account and scans")

    def admin_list_all_runs(self, limit: int = 80) -> List[Dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT sr.analysis_id, sr.user_id, u.username, sr.created_at, sr.filename,
                       sr.is_valid_mri, sr.is_tumor, sr.predicted_subtype,
                       sr.confidence_percent, sr.volume_cm3
                FROM scan_runs sr
                JOIN users u ON u.id = sr.user_id
                ORDER BY sr.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["analysis_id"],
                    "user_id": r["user_id"],
                    "owner": r["username"],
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

    def admin_get_run_detail(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM scan_runs WHERE analysis_id = ? LIMIT 1",
                (analysis_id,),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["result_json"])

    def admin_delete_run(self, analysis_id: str, actor_username: str) -> bool:
        self.ensure_initialized()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scan_runs WHERE analysis_id = ?", (analysis_id,))
            if cur.rowcount == 0:
                return False
            self._log_audit(conn, actor_username, "ADMIN_DELETE_SCAN", analysis_id, "Removed scan analysis record")
            return True

    def list_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, actor_username, action, target, detail, created_at FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "actor": r["actor_username"],
                    "action": r["action"],
                    "target": r["target"],
                    "detail": r["detail"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
