"""
backend/database.py
-------------------
Relational persistence layer for users, chat threads, messages, and arena votes.
Supports zero-config SQLite locally/CI and PostgreSQL (e.g., Supabase / Render Postgres)
when DATABASE_URL starts with `postgres://` or `postgresql://`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatDatabase:
    """Thread-safe relational store abstracting SQLite and PostgreSQL."""

    def __init__(self, database_url: str = "sqlite:///./agent_mind.db"):
        self.database_url = database_url
        self.is_postgres = database_url.startswith(("postgres://", "postgresql://"))
        self._lock = threading.RLock()
        self._memory_conn: Optional[sqlite3.Connection] = None

        if not self.is_postgres:
            path = database_url.replace("sqlite:///", "", 1) if database_url.startswith("sqlite:///") else database_url
            self.sqlite_path = path
            if path == ":memory:":
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
        else:
            self.sqlite_path = ""

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.is_postgres:
            try:
                import psycopg  # type: ignore
                from psycopg.rows import dict_row  # type: ignore

                conn = psycopg.connect(
                    self.database_url,
                    row_factory=dict_row,
                    prepare_threshold=None,
                )
            except ImportError:
                import psycopg2  # type: ignore
                import psycopg2.extras  # type: ignore

                conn = psycopg2.connect(self.database_url, cursor_factory=psycopg2.extras.RealDictCursor)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            with self._lock:
                if self._memory_conn is not None:
                    conn = self._memory_conn
                    try:
                        yield conn
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
                else:
                    conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA foreign_keys = ON;")
                    try:
                        yield conn
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
                    finally:
                        conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_postgres else query

    def _execute(self, conn: Any, query: str, params: tuple = ()) -> Any:
        sql = self._sql(query)
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur

    @staticmethod
    def _row_to_dict(row: Any) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        return dict(row)

    def init_schema(self) -> None:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'local',
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS chat_threads (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                route TEXT DEFAULT '',
                routing_latency_ms REAL DEFAULT 0.0,
                winner_model TEXT DEFAULT '',
                loser_model TEXT DEFAULT '',
                loser_content TEXT DEFAULT '',
                judge_source TEXT DEFAULT '',
                eval_scores_json TEXT DEFAULT '{}',
                human_overridden INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id) REFERENCES chat_threads(id) ON DELETE CASCADE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS arena_votes (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                original_winner TEXT NOT NULL,
                promoted_winner TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS otp_challenges (
                email TEXT NOT NULL,
                purpose TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                external_user_id TEXT DEFAULT '',
                name TEXT DEFAULT '',
                password_hash TEXT DEFAULT '',
                attempts INTEGER NOT NULL DEFAULT 0,
                expires_at REAL NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (email, purpose)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_chat_threads_user_updated ON chat_threads (user_id, updated_at)",
            "CREATE INDEX IF NOT EXISTS idx_messages_thread_created ON messages (thread_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_arena_votes_user ON arena_votes (user_id, message_id)",
        ]
        postgres_hardening = [
            "ALTER TABLE users ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE chat_threads ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE messages ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE arena_votes ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE otp_challenges ENABLE ROW LEVEL SECURITY",
            """
            DO $$
            BEGIN
                REVOKE ALL ON TABLE users, chat_threads, messages, arena_votes, otp_challenges FROM anon, authenticated;
            EXCEPTION WHEN undefined_object THEN
                NULL;
            END $$;
            """,
        ]
        with self._connect() as conn:
            for stmt in ddl_statements:
                self._execute(conn, stmt)
            if self.is_postgres:
                for stmt in postgres_hardening:
                    self._execute(conn, stmt)

    def ping(self) -> bool:
        try:
            with self._connect() as conn:
                self._execute(conn, "SELECT 1")
            return True
        except Exception:
            return False

    # ── Users ───────────────────────────────────────────────────────────────

    def create_user(
        self,
        email: str,
        name: str,
        password_hash: str,
        provider: str = "local",
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        uid = user_id or str(uuid.uuid4())
        now = _utc_now()
        norm_email = email.strip().lower()
        with self._connect() as conn:
            self._execute(
                conn,
                "INSERT INTO users (id, email, name, password_hash, provider, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (uid, norm_email, name.strip(), password_hash, provider, now),
            )
        return {
            "id": uid,
            "email": norm_email,
            "name": name.strip(),
            "provider": provider,
            "created_at": now,
        }

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            cur = self._execute(conn, "SELECT * FROM users WHERE email = ?", (norm_email,))
            return self._row_to_dict(cur.fetchone())

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            cur = self._execute(conn, "SELECT * FROM users WHERE id = ?", (user_id,))
            return self._row_to_dict(cur.fetchone())

    def upsert_external_user(self, user_id: str, email: str, name: str, provider: str = "supabase") -> Dict[str, Any]:
        existing = self.get_user_by_id(user_id)
        if existing:
            return existing
        if email:
            by_email = self.get_user_by_email(email)
            if by_email:
                return by_email
        return self.create_user(
            email=email or f"{user_id}@supabase.local",
            name=name or (email.split("@")[0] if email else "User"),
            password_hash="EXTERNAL_OAUTH_ONLY",
            provider=provider,
            user_id=user_id,
        )

    def update_user_credentials(
        self,
        user_id: str,
        name: str,
        password_hash: str,
        provider: str = "local",
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            self._execute(
                conn,
                "UPDATE users SET name = ?, password_hash = ?, provider = ? WHERE id = ?",
                (name.strip(), password_hash, provider, user_id),
            )
        return self.get_user_by_id(user_id)

    # ── Threads & Messages ──────────────────────────────────────────────────

    def create_thread(self, user_id: str, title: str) -> Dict[str, Any]:
        tid = str(uuid.uuid4())
        now = _utc_now()
        clean_title = (title or "New Chat").strip()[:80]
        with self._connect() as conn:
            self._execute(
                conn,
                "INSERT INTO chat_threads (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (tid, user_id, clean_title, now, now),
            )
        return {"id": tid, "user_id": user_id, "title": clean_title, "created_at": now, "updated_at": now}

    def get_thread(self, thread_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            cur = self._execute(
                conn,
                "SELECT * FROM chat_threads WHERE id = ? AND user_id = ?",
                (thread_id, user_id),
            )
            return self._row_to_dict(cur.fetchone())

    def list_threads(self, user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = self._execute(
                conn,
                "SELECT * FROM chat_threads WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                (user_id, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def save_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        route: str = "",
        routing_latency_ms: float = 0.0,
        winner_model: str = "",
        loser_model: str = "",
        loser_content: str = "",
        judge_source: str = "",
        eval_scores: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mid = str(uuid.uuid4())
        now = _utc_now()
        scores_json = json.dumps(eval_scores or {})
        with self._connect() as conn:
            self._execute(
                conn,
                """
                INSERT INTO messages (
                    id, thread_id, role, content, route, routing_latency_ms,
                    winner_model, loser_model, loser_content, judge_source,
                    eval_scores_json, human_overridden, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    mid, thread_id, role, content, route, routing_latency_ms,
                    winner_model, loser_model, loser_content, judge_source,
                    scores_json, now,
                ),
            )
            self._execute(conn, "UPDATE chat_threads SET updated_at = ? WHERE id = ?", (now, thread_id))
        return {
            "id": mid,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "route": route,
            "routing_latency_ms": routing_latency_ms,
            "winner_model": winner_model,
            "loser_model": loser_model,
            "loser_content": loser_content,
            "judge_source": judge_source,
            "eval_scores": eval_scores or {},
            "human_overridden": False,
            "created_at": now,
        }

    def list_messages(self, thread_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = self._execute(
                conn,
                "SELECT * FROM messages WHERE thread_id = ? ORDER BY created_at ASC LIMIT ?",
                (thread_id, limit),
            )
            rows = []
            for r in cur.fetchall():
                d = dict(r)
                try:
                    d["eval_scores"] = json.loads(d.pop("eval_scores_json", "{}") or "{}")
                except Exception:
                    d["eval_scores"] = {}
                d["human_overridden"] = bool(d.get("human_overridden", 0))
                rows.append(d)
            return rows

    def promote_message_winner(self, thread_id: str, message_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        thread = self.get_thread(thread_id, user_id)
        if not thread:
            return None
        with self._connect() as conn:
            cur = self._execute(
                conn,
                "SELECT * FROM messages WHERE id = ? AND thread_id = ?",
                (message_id, thread_id),
            )
            row = self._row_to_dict(cur.fetchone())
            if not row or not row.get("loser_content"):
                return None

            orig_winner = row.get("winner_model") or "Candidate A"
            new_winner = row.get("loser_model") or "Candidate B"
            new_content = row["loser_content"]
            old_winner_content = row["content"]
            now = _utc_now()

            self._execute(
                conn,
                """
                UPDATE messages
                SET content = ?, winner_model = ?, loser_model = ?, loser_content = ?,
                    judge_source = 'Human Override', human_overridden = 1
                WHERE id = ?
                """,
                (new_content, new_winner, orig_winner, old_winner_content, message_id),
            )
            self._execute(
                conn,
                """
                INSERT INTO arena_votes (id, message_id, thread_id, user_id, original_winner, promoted_winner, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), message_id, thread_id, user_id, orig_winner, new_winner, now),
            )
            return {
                "message_id": message_id,
                "thread_id": thread_id,
                "original_winner": orig_winner,
                "promoted_winner": new_winner,
                "content": new_content,
            }

    # ── Custom Email OTP Challenges ─────────────────────────────────────────

    def upsert_otp_challenge(
        self,
        email: str,
        purpose: str,
        otp_hash: str,
        expires_at: float,
        created_at: float,
        external_user_id: str = "",
        name: str = "",
        password_hash: str = "",
    ) -> None:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            self._execute(conn, "DELETE FROM otp_challenges WHERE email = ? AND purpose = ?", (norm_email, purpose))
            self._execute(
                conn,
                """
                INSERT INTO otp_challenges (
                    email, purpose, otp_hash, external_user_id, name, password_hash, attempts, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (norm_email, purpose, otp_hash, external_user_id, name.strip(), password_hash, expires_at, created_at),
            )

    def get_otp_challenge(self, email: str, purpose: str) -> Optional[Dict[str, Any]]:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            cur = self._execute(
                conn,
                "SELECT * FROM otp_challenges WHERE email = ? AND purpose = ?",
                (norm_email, purpose),
            )
            return self._row_to_dict(cur.fetchone())

    def increment_otp_attempts(self, email: str, purpose: str) -> None:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            self._execute(
                conn,
                "UPDATE otp_challenges SET attempts = attempts + 1 WHERE email = ? AND purpose = ?",
                (norm_email, purpose),
            )

    def delete_otp_challenge(self, email: str, purpose: str) -> None:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            self._execute(conn, "DELETE FROM otp_challenges WHERE email = ? AND purpose = ?", (norm_email, purpose))

