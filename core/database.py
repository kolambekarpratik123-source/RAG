"""SQLite store for collections, documents, PII audit logs, chat and feedback."""
from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
  id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  doc_name TEXT NOT NULL, stored_path TEXT NOT NULL, is_redacted INTEGER NOT NULL,
  pages INTEGER NOT NULL, chunks INTEGER NOT NULL, flagged_chunks INTEGER NOT NULL, created_at TEXT NOT NULL,
  UNIQUE (collection_id, doc_name));
CREATE TABLE IF NOT EXISTS pii_audit_logs (
  id TEXT PRIMARY KEY, document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
  original_filename TEXT NOT NULL, redacted_filename TEXT NOT NULL, total_entities INTEGER NOT NULL,
  breakdown TEXT NOT NULL, warnings TEXT NOT NULL, vetoed INTEGER NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chat_sessions (
  id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
  role TEXT NOT NULL, content TEXT NOT NULL, mode TEXT, retrieval_ms REAL, generation_ms REAL,
  citations_valid INTEGER, refused INTEGER, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
  message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
  rating INTEGER NOT NULL CHECK (rating IN (-1, 1)), created_at TEXT NOT NULL);
"""


def new_id() -> str:
    return uuid.uuid4().hex


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _all(self, sql: str, *args) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, args)]

    def _one(self, sql: str, *args) -> dict | None:
        rows = self._all(sql, *args)
        return rows[0] if rows else None

    def _run(self, sql: str, *args) -> int:
        with self._conn() as c:
            return c.execute(sql, args).rowcount

    # collections
    def add_collection(self, name: str) -> dict:
        cid = new_id()
        self._run("INSERT INTO collections VALUES (?,?,?)", cid, name, _now())
        return self.collection(cid)

    def collection(self, cid: str) -> dict | None:
        return self._one("SELECT * FROM collections WHERE id=?", cid)

    def collections(self) -> list[dict]:
        return self._all("SELECT c.*, COUNT(d.id) AS documents FROM collections c "
                         "LEFT JOIN documents d ON d.collection_id=c.id GROUP BY c.id ORDER BY c.created_at")

    def delete_collection(self, cid: str) -> bool:
        return bool(self._run("DELETE FROM collections WHERE id=?", cid))

    # documents
    def add_document(self, doc_id, cid, name, stored_path, is_redacted, pages, chunks, flagged) -> dict:
        self._run("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)", doc_id, cid, name, stored_path,
                  int(is_redacted), pages, chunks, flagged, _now())
        return self.document(doc_id)

    def document(self, doc_id: str) -> dict | None:
        return self._one("SELECT * FROM documents WHERE id=?", doc_id)

    def documents(self, cid: str | None = None) -> list[dict]:
        if cid:
            return self._all("SELECT * FROM documents WHERE collection_id=? ORDER BY created_at", cid)
        return self._all("SELECT * FROM documents ORDER BY created_at")

    def update_chunk_counts(self, doc_id: str, chunks: int, flagged: int) -> None:
        self._run("UPDATE documents SET chunks=?, flagged_chunks=? WHERE id=?", chunks, flagged, doc_id)

    def delete_document(self, doc_id: str) -> bool:
        return bool(self._run("DELETE FROM documents WHERE id=?", doc_id))

    # audit
    def add_audit(self, doc_id, original, redacted, report) -> None:
        self._run("INSERT INTO pii_audit_logs VALUES (?,?,?,?,?,?,?,?,?)", new_id(), doc_id, original, redacted,
                  report.redactions, json.dumps(report.entities), json.dumps(report.warnings), report.vetoed, _now())

    def audits(self) -> list[dict]:
        rows = self._all("SELECT * FROM pii_audit_logs ORDER BY created_at DESC")
        for r in rows:
            r["breakdown"], r["warnings"] = json.loads(r["breakdown"]), json.loads(r["warnings"])
        return rows

    # chat
    def add_session(self, cid: str) -> str:
        sid = new_id()
        self._run("INSERT INTO chat_sessions VALUES (?,?,?)", sid, cid, _now())
        return sid

    def session(self, sid: str) -> dict | None:
        return self._one("SELECT * FROM chat_sessions WHERE id=?", sid)

    def add_message(self, sid, role, content, mode=None, retrieval_ms=None, generation_ms=None,
                    citations_valid=None, refused=None) -> str:
        mid = new_id()
        self._run("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)", mid, sid, role, content, mode,
                  retrieval_ms, generation_ms, citations_valid, refused, _now())
        return mid

    def messages(self, sid: str) -> list[dict]:
        return self._all("SELECT * FROM messages WHERE session_id=? ORDER BY rowid", sid)

    def add_feedback(self, message_id: str, rating: int) -> None:
        self._run("INSERT INTO feedback VALUES (?,?,?) ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating",
                  message_id, rating, _now())

    def message(self, mid: str) -> dict | None:
        return self._one("SELECT * FROM messages WHERE id=?", mid)

    def analytics(self) -> dict:
        by_type: dict[str, int] = {}
        audits = self.audits()
        for a in audits:
            for k, v in a["breakdown"].items():
                by_type[k] = by_type.get(k, 0) + v
        answers = self._all("SELECT mode, retrieval_ms, generation_ms, citations_valid, refused, created_at "
                            "FROM messages WHERE role='assistant' ORDER BY rowid")
        ratings = [r["rating"] for r in self._all("SELECT rating FROM feedback")]
        return {"entities_by_type": by_type, "entities_total": sum(by_type.values()),
                "documents": len(self.documents()), "collections": len(self.collections()),
                "answers": answers, "thumbs_up": ratings.count(1), "thumbs_down": ratings.count(-1)}
