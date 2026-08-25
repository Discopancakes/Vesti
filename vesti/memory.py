"""Persistent conversation history and long-term memory.

Two things live here:

* **Conversations** -- every message, so you can close the tab and come back.
* **Memories** -- durable facts the bot chose to keep, retrieved by semantic
  similarity against locally-computed embeddings.

Storage is one SQLite file. Embeddings are stored as raw float32 blobs and
scored with numpy; at the scale a personal assistant accumulates (tens of
thousands of rows) a brute-force cosine scan is well under a millisecond, and it
saves you from running a vector database at home.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New chat',
    persona     TEXT NOT NULL DEFAULT 'grok',
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    archived    INTEGER NOT NULL DEFAULT 0,
    summary     TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL,
    content          TEXT NOT NULL DEFAULT '',
    tool_calls       TEXT,
    tool_call_id     TEXT,
    name             TEXT,
    images           TEXT,
    created_at       REAL NOT NULL,
    compacted        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'fact',
    source      TEXT NOT NULL DEFAULT '',
    embedding   BLOB,
    created_at  REAL NOT NULL,
    accessed_at REAL NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL DEFAULT '',
    message_id      INTEGER,
    rating          TEXT NOT NULL,
    note            TEXT NOT NULL DEFAULT '',
    model           TEXT NOT NULL DEFAULT '',
    category        TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_model ON feedback(category, model);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT NOT NULL,
    chunk       INTEGER NOT NULL DEFAULT 0,
    text        TEXT NOT NULL,
    embedding   BLOB,
    mtime       REAL NOT NULL DEFAULT 0,
    indexed_at  REAL NOT NULL,
    UNIQUE(path, chunk)
);
CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    text, content='documents', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, text)
        VALUES('delete', old.id, old.text);
END;

CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT PRIMARY KEY,
    prompt          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued',
    conversation_id TEXT NOT NULL DEFAULT '',
    origin          TEXT NOT NULL DEFAULT '',
    persona         TEXT NOT NULL DEFAULT '',
    result          TEXT NOT NULL DEFAULT '',
    error           TEXT NOT NULL DEFAULT '',
    steps           TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    started_at      REAL,
    finished_at     REAL,
    notified        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, created_at);

CREATE TABLE IF NOT EXISTS schedules (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL DEFAULT '',
    prompt       TEXT NOT NULL,
    spec         TEXT NOT NULL,
    persona      TEXT NOT NULL DEFAULT '',
    origin       TEXT NOT NULL DEFAULT '',
    enabled      INTEGER NOT NULL DEFAULT 1,
    created_at   REAL NOT NULL,
    next_run_at  REAL NOT NULL,
    last_run_at  REAL,
    runs         INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_schedules_due ON schedules(enabled, next_run_at);

CREATE TABLE IF NOT EXISTS push_subscriptions (
    endpoint    TEXT PRIMARY KEY,
    keys        TEXT NOT NULL,
    created_at  REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text, content='memories', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


@dataclass
class Memory:
    id: int
    text: str
    kind: str
    source: str
    created_at: float
    score: float = 0.0


class Store:
    """SQLite-backed store. Safe to share across the app's async tasks."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created.

        SQLite has no ADD COLUMN IF NOT EXISTS, so check the table info first.
        Existing rows take the column default, which is what we want.
        """
        for table, column, ddl in (
            ("conversations", "summary", "TEXT NOT NULL DEFAULT ''"),
            ("messages", "compacted", "INTEGER NOT NULL DEFAULT 0"),
        ):
            existing = {
                row["name"] for row in self.db.execute(f"PRAGMA table_info({table})")
            }
            if column not in existing:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def close(self) -> None:
        self.db.close()

    # ---- conversations -------------------------------------------------

    def create_conversation(self, title: str = "New chat", persona: str = "grok") -> str:
        conversation_id = uuid.uuid4().hex[:12]
        now = time.time()
        self.db.execute(
            "INSERT INTO conversations (id, title, persona, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conversation_id, title, persona, now, now),
        )
        self.db.commit()
        return conversation_id

    def ensure_conversation(self, conversation_id: str | None, persona: str = "grok") -> str:
        if conversation_id:
            row = self.db.execute(
                "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row:
                return conversation_id
            # Honour a client-chosen id rather than silently handing back a new one.
            now = time.time()
            self.db.execute(
                "INSERT INTO conversations (id, persona, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, persona, now, now),
            )
            self.db.commit()
            return conversation_id
        return self.create_conversation(persona=persona)

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT c.id, c.title, c.persona, c.created_at, c.updated_at,"
            "       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS messages "
            "FROM conversations c WHERE c.archived = 0 "
            "ORDER BY c.updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        self.db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title[:120], time.time(), conversation_id),
        )
        self.db.commit()

    def delete_conversation(self, conversation_id: str) -> None:
        self.db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        self.db.commit()

    def get_title(self, conversation_id: str) -> str:
        row = self.db.execute(
            "SELECT title FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        return row["title"] if row else "New chat"

    # ---- messages ------------------------------------------------------

    def add_message(self, conversation_id: str, message: dict[str, Any]) -> int:
        cursor = self.db.execute(
            "INSERT INTO messages "
            "(conversation_id, role, content, tool_calls, tool_call_id, name, images, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                conversation_id,
                message.get("role", "user"),
                message.get("content", "") or "",
                json.dumps(message["tool_calls"]) if message.get("tool_calls") else None,
                message.get("tool_call_id"),
                message.get("name"),
                json.dumps(message["images"]) if message.get("images") else None,
                time.time(),
            ),
        )
        self.db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (time.time(), conversation_id),
        )
        self.db.commit()
        return int(cursor.lastrowid)

    def get_messages(
        self,
        conversation_id: str,
        limit: int | None = None,
        *,
        include_compacted: bool = True,
    ) -> list[dict[str, Any]]:
        """Messages in chronological order.

        `include_compacted=False` skips messages already folded into the
        conversation summary -- that is what the agent sends to the model.
        Transcript replay in the UI still wants everything.
        """
        where = "conversation_id = ?"
        if not include_compacted:
            where += " AND compacted = 0"
        params: tuple[Any, ...] = (conversation_id,)
        query = f"SELECT * FROM messages WHERE {where} ORDER BY id"
        if limit:
            # Take the newest `limit` rows, then restore chronological order.
            query = (
                f"SELECT * FROM (SELECT * FROM messages WHERE {where} "
                "ORDER BY id DESC LIMIT ?) ORDER BY id"
            )
            params = (conversation_id, limit)
        rows = self.db.execute(query, params).fetchall()
        return [_row_to_message(row) for row in rows]

    def count_messages(self, conversation_id: str, *, include_compacted: bool = True) -> int:
        where = "conversation_id = ?"
        if not include_compacted:
            where += " AND compacted = 0"
        row = self.db.execute(
            f"SELECT COUNT(*) AS n FROM messages WHERE {where}", (conversation_id,)
        ).fetchone()
        return int(row["n"])

    # ---- compaction ----------------------------------------------------

    def get_summary(self, conversation_id: str) -> str:
        row = self.db.execute(
            "SELECT summary FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        return row["summary"] if row else ""

    def set_summary(self, conversation_id: str, summary: str) -> None:
        self.db.execute(
            "UPDATE conversations SET summary = ? WHERE id = ?", (summary, conversation_id)
        )
        self.db.commit()

    def pending_compaction(self, conversation_id: str, keep: int) -> list[dict[str, Any]]:
        """Live messages old enough to fold into the summary, oldest first.

        The most recent `keep` messages are always left alone so the model
        keeps verbatim access to the immediate conversation.
        """
        rows = self.db.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND compacted = 0 "
            "ORDER BY id DESC LIMIT -1 OFFSET ?",
            (conversation_id, keep),
        ).fetchall()
        return [{**_row_to_message(row), "id": row["id"]} for row in reversed(rows)]

    def mark_compacted(self, message_ids: list[int]) -> None:
        if not message_ids:
            return
        self.db.executemany(
            "UPDATE messages SET compacted = 1 WHERE id = ?",
            [(message_id,) for message_id in message_ids],
        )
        self.db.commit()

    # ---- memories ------------------------------------------------------

    def add_memory(
        self,
        text: str,
        *,
        kind: str = "fact",
        source: str = "",
        embedding: Sequence[float] | None = None,
    ) -> int:
        text = text.strip()
        if not text:
            return 0
        existing = self.db.execute(
            "SELECT id FROM memories WHERE text = ?", (text,)
        ).fetchone()
        if existing:
            self.db.execute(
                "UPDATE memories SET accessed_at = ? WHERE id = ?", (time.time(), existing["id"])
            )
            self.db.commit()
            return int(existing["id"])
        now = time.time()
        cursor = self.db.execute(
            "INSERT INTO memories (text, kind, source, embedding, created_at, accessed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (text, kind, source, _pack(embedding), now, now),
        )
        self.db.commit()
        return int(cursor.lastrowid)

    def set_embedding(self, memory_id: int, embedding: Sequence[float]) -> None:
        self.db.execute(
            "UPDATE memories SET embedding = ? WHERE id = ?", (_pack(embedding), memory_id)
        )
        self.db.commit()

    def all_memories(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT id, text, kind, source, created_at, hits FROM memories "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def delete_memory(self, memory_id: int) -> None:
        self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.db.commit()

    def search_memories_text(self, query: str, limit: int = 6) -> list[Memory]:
        """Keyword search. Used on its own when no embedding model is available."""
        cleaned = " ".join(
            f'"{token}"' for token in query.replace('"', " ").split() if len(token) > 1
        )
        if not cleaned:
            return []
        try:
            rows = self.db.execute(
                "SELECT m.id, m.text, m.kind, m.source, m.created_at, bm25(memories_fts) AS rank "
                "FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid "
                "WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?",
                (cleaned, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            Memory(
                id=row["id"],
                text=row["text"],
                kind=row["kind"],
                source=row["source"],
                created_at=row["created_at"],
                # bm25 returns lower-is-better; map it into a rough 0..1 band.
                score=1.0 / (1.0 + max(0.0, -row["rank"])),
            )
            for row in rows
        ]

    def search_memories_vector(
        self, embedding: Sequence[float], limit: int = 6, min_similarity: float = 0.0
    ) -> list[Memory]:
        rows = self.db.execute(
            "SELECT id, text, kind, source, created_at, embedding FROM memories "
            "WHERE embedding IS NOT NULL"
        ).fetchall()
        results = [
            Memory(
                id=row["id"],
                text=row["text"],
                kind=row["kind"],
                source=row["source"],
                created_at=row["created_at"],
                score=score,
            )
            for row, score in _rank(rows, embedding, limit, min_similarity)
        ]
        if results:
            self._touch([memory.id for memory in results])
        return results

    def _touch(self, ids: Iterable[int]) -> None:
        now = time.time()
        self.db.executemany(
            "UPDATE memories SET accessed_at = ?, hits = hits + 1 WHERE id = ?",
            [(now, memory_id) for memory_id in ids],
        )
        self.db.commit()

    # ---- feedback --------------------------------------------------------

    def add_feedback(
        self,
        rating: str,
        *,
        conversation_id: str = "",
        message_id: int | None = None,
        note: str = "",
        model: str = "",
        category: str = "",
    ) -> int:
        cursor = self.db.execute(
            "INSERT INTO feedback "
            "(conversation_id, message_id, rating, note, model, category, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (conversation_id, message_id, rating, note, model, category, time.time()),
        )
        self.db.commit()
        return int(cursor.lastrowid)

    def model_scores(self) -> dict[tuple[str, str], dict[str, int]]:
        """Up/down counts per (category, model), for the router to consult."""
        rows = self.db.execute(
            "SELECT category, model, rating, COUNT(*) AS n FROM feedback "
            "WHERE model != '' AND category != '' GROUP BY category, model, rating"
        ).fetchall()
        scores: dict[tuple[str, str], dict[str, int]] = {}
        for row in rows:
            slot = scores.setdefault((row["category"], row["model"]), {"up": 0, "down": 0})
            if row["rating"] in slot:
                slot[row["rating"]] += int(row["n"])
        return scores

    def feedback_summary(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    # ---- documents -------------------------------------------------------

    def replace_document(
        self, path: str, chunks: list[tuple[str, Sequence[float] | None]], mtime: float
    ) -> int:
        """Store a file's chunks, replacing whatever was indexed before."""
        self.db.execute("DELETE FROM documents WHERE path = ?", (path,))
        now = time.time()
        self.db.executemany(
            "INSERT INTO documents (path, chunk, text, embedding, mtime, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (path, index, text, _pack(embedding), mtime, now)
                for index, (text, embedding) in enumerate(chunks)
            ],
        )
        self.db.commit()
        return len(chunks)

    def forget_document(self, path: str) -> None:
        self.db.execute("DELETE FROM documents WHERE path = ?", (path,))
        self.db.commit()

    def indexed_files(self) -> dict[str, float]:
        """Map of indexed path -> the mtime it was indexed at."""
        rows = self.db.execute(
            "SELECT path, MAX(mtime) AS mtime FROM documents GROUP BY path"
        ).fetchall()
        return {row["path"]: row["mtime"] for row in rows}

    def document_stats(self) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT COUNT(*) AS chunks, COUNT(DISTINCT path) AS files, "
            "SUM(embedding IS NOT NULL) AS embedded FROM documents"
        ).fetchone()
        return {
            "files": int(row["files"] or 0),
            "chunks": int(row["chunks"] or 0),
            "embedded": int(row["embedded"] or 0),
        }

    def search_documents_vector(
        self, embedding: Sequence[float], limit: int = 6, min_similarity: float = 0.0
    ) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT id, path, chunk, text, embedding FROM documents "
            "WHERE embedding IS NOT NULL"
        ).fetchall()
        scored = _rank(rows, embedding, limit, min_similarity)
        return [
            {"path": row["path"], "chunk": row["chunk"], "text": row["text"], "score": score}
            for row, score in scored
        ]

    def search_documents_text(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        cleaned = " ".join(
            f'"{token}"' for token in query.replace('"', " ").split() if len(token) > 1
        )
        if not cleaned:
            return []
        try:
            rows = self.db.execute(
                "SELECT d.path, d.chunk, d.text, bm25(documents_fts) AS rank "
                "FROM documents_fts JOIN documents d ON d.id = documents_fts.rowid "
                "WHERE documents_fts MATCH ? ORDER BY rank LIMIT ?",
                (cleaned, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            {
                "path": row["path"],
                "chunk": row["chunk"],
                "text": row["text"],
                "score": 1.0 / (1.0 + max(0.0, -row["rank"])),
            }
            for row in rows
        ]

    # ---- background tasks ----------------------------------------------

    def create_task(
        self,
        prompt: str,
        *,
        conversation_id: str = "",
        origin: str = "",
        persona: str = "",
    ) -> str:
        task_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO tasks (id, prompt, conversation_id, origin, persona, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (task_id, prompt, conversation_id, origin, persona, time.time()),
        )
        self.db.commit()
        return task_id

    def claim_task(self) -> dict[str, Any] | None:
        """Take the oldest queued task, atomically."""
        cursor = self.db.execute(
            "UPDATE tasks SET status = 'running', started_at = ? WHERE id = ("
            "  SELECT id FROM tasks WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ") RETURNING *",
            (time.time(),),
        )
        row = cursor.fetchone()
        self.db.commit()
        return dict(row) if row else None

    def finish_task(
        self, task_id: str, *, result: str = "", error: str = "", steps: str = ""
    ) -> None:
        self.db.execute(
            "UPDATE tasks SET status = ?, result = ?, error = ?, steps = ?, finished_at = ? "
            "WHERE id = ?",
            (
                "failed" if error else "done",
                result,
                error,
                steps,
                time.time(),
                task_id,
            ),
        )
        self.db.commit()

    def cancel_task(self, task_id: str) -> bool:
        cursor = self.db.execute(
            "UPDATE tasks SET status = 'cancelled', finished_at = ? "
            "WHERE id = ? AND status IN ('queued', 'running')",
            (time.time(), task_id),
        )
        self.db.commit()
        return cursor.rowcount > 0

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(row) if row else None

    def list_tasks(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM tasks"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC LIMIT ?"
        rows = self.db.execute(query, (*params, limit)).fetchall()
        return [dict(row) for row in rows]

    def mark_notified(self, task_id: str) -> None:
        self.db.execute("UPDATE tasks SET notified = 1 WHERE id = ?", (task_id,))
        self.db.commit()

    def requeue_running(self) -> int:
        """Return tasks left mid-flight by a crash to the queue on startup."""
        cursor = self.db.execute(
            "UPDATE tasks SET status = 'queued', started_at = NULL WHERE status = 'running'"
        )
        self.db.commit()
        return cursor.rowcount

    # ---- schedules -------------------------------------------------------

    def create_schedule(
        self,
        prompt: str,
        spec: str,
        next_run_at: float,
        *,
        name: str = "",
        persona: str = "",
        origin: str = "",
    ) -> str:
        schedule_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO schedules "
            "(id, name, prompt, spec, persona, origin, created_at, next_run_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (schedule_id, name, prompt, spec, persona, origin, time.time(), next_run_at),
        )
        self.db.commit()
        return schedule_id

    def due_schedules(self, now: float) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM schedules WHERE enabled = 1 AND next_run_at <= ? "
            "ORDER BY next_run_at",
            (now,),
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_schedule_run(self, schedule_id: str, next_run_at: float, when: float) -> None:
        self.db.execute(
            "UPDATE schedules SET last_run_at = ?, next_run_at = ?, runs = runs + 1 "
            "WHERE id = ?",
            (when, next_run_at, schedule_id),
        )
        self.db.commit()

    def list_schedules(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM schedules ORDER BY next_run_at"
        ).fetchall()
        return [dict(row) for row in rows]

    def get_schedule(self, schedule_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT * FROM schedules WHERE id = ?", (schedule_id,)
        ).fetchone()
        return dict(row) if row else None

    def set_schedule_enabled(self, schedule_id: str, enabled: bool) -> bool:
        cursor = self.db.execute(
            "UPDATE schedules SET enabled = ? WHERE id = ?",
            (1 if enabled else 0, schedule_id),
        )
        self.db.commit()
        return cursor.rowcount > 0

    def delete_schedule(self, schedule_id: str) -> bool:
        cursor = self.db.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))
        self.db.commit()
        return cursor.rowcount > 0

    # ---- web push subscriptions ------------------------------------------

    def add_subscription(self, endpoint: str, keys: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO push_subscriptions (endpoint, keys, created_at) "
            "VALUES (?, ?, ?)",
            (endpoint, json.dumps(keys), time.time()),
        )
        self.db.commit()

    def list_subscriptions(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM push_subscriptions").fetchall()
        return [{"endpoint": r["endpoint"], "keys": json.loads(r["keys"])} for r in rows]

    def remove_subscription(self, endpoint: str) -> None:
        self.db.execute("DELETE FROM push_subscriptions WHERE endpoint = ?", (endpoint,))
        self.db.commit()

    def stats(self) -> dict[str, Any]:
        def scalar(sql: str) -> int:
            return int(self.db.execute(sql).fetchone()[0])

        return {
            "conversations": scalar("SELECT COUNT(*) FROM conversations"),
            "messages": scalar("SELECT COUNT(*) FROM messages"),
            "memories": scalar("SELECT COUNT(*) FROM memories"),
            "embedded": scalar("SELECT COUNT(*) FROM memories WHERE embedding IS NOT NULL"),
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    message: dict[str, Any] = {"role": row["role"], "content": row["content"]}
    if row["tool_calls"]:
        message["tool_calls"] = json.loads(row["tool_calls"])
    if row["tool_call_id"]:
        message["tool_call_id"] = row["tool_call_id"]
    if row["name"]:
        message["name"] = row["name"]
    if row["images"]:
        message["images"] = json.loads(row["images"])
    return message


def _rank(
    rows: list[sqlite3.Row], embedding: Sequence[float], limit: int, min_similarity: float
) -> list[tuple[sqlite3.Row, float]]:
    """Cosine-rank rows carrying an `embedding` blob against a query vector."""
    if not rows:
        return []
    query = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(query)
    if norm == 0:
        return []
    query = query / norm

    vectors, keep = [], []
    for row in rows:
        vector = _unpack(row["embedding"])
        if vector.size != query.size:
            continue  # embedding model changed; skip stale rows
        vectors.append(vector)
        keep.append(row)
    if not vectors:
        return []

    matrix = np.vstack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    scores = (matrix / norms) @ query

    out = []
    for index in np.argsort(-scores)[:limit]:
        score = float(scores[index])
        if score >= min_similarity:
            out.append((keep[index], score))
    return out


def _pack(embedding: Sequence[float] | None) -> bytes | None:
    if embedding is None:
        return None
    return np.asarray(embedding, dtype=np.float32).tobytes()


def _unpack(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class MemoryManager:
    """Async facade over :class:`Store` that adds embeddings.

    Embedding is best-effort: if the embed model isn't pulled or the daemon is
    down, memories are still stored and still found by keyword search. Losing
    semantic recall is a degradation, not an outage.
    """

    def __init__(self, store: Store, backend: Any, settings: Any):
        self.store = store
        self.backend = backend
        self.settings = settings
        self._embeddings_ok = True

    @property
    def enabled(self) -> bool:
        return bool(self.settings.memory.enabled)

    async def _embed(self, text: str) -> list[float] | None:
        if not self._embeddings_ok:
            return None
        try:
            vectors = await self.backend.embed([text])
        except Exception:
            # Remember the failure so we stop retrying on every single turn.
            self._embeddings_ok = False
            return None
        return vectors[0] if vectors else None

    async def remember(self, text: str, *, kind: str = "fact", source: str = "") -> int:
        if not self.enabled:
            return 0
        embedding = await self._embed(text)
        return self.store.add_memory(text, kind=kind, source=source, embedding=embedding)

    async def recall(self, query: str, limit: int | None = None) -> list[Memory]:
        if not self.enabled:
            return []
        limit = limit or self.settings.memory.recall_top_k
        embedding = await self._embed(query)
        if embedding is not None:
            hits = self.store.search_memories_vector(
                embedding, limit=limit, min_similarity=self.settings.memory.min_similarity
            )
            if hits:
                return hits
        return self.store.search_memories_text(query, limit=limit)

    async def context_block(self, query: str) -> str:
        """Relevant memories, formatted for injection into the system prompt."""
        hits = await self.recall(query)
        if not hits:
            return ""
        lines = "\n".join(f"- {hit.text}" for hit in hits)
        return (
            "Things you remember about this user, from earlier conversations:\n"
            f"{lines}\n"
            "Use them when relevant. Don't announce that you're consulting memory."
        )

    # ---- compaction ----------------------------------------------------

    async def maybe_compact(self, conversation_id: str, keep: int = 20) -> bool:
        """Fold old messages into a running summary once a chat gets long.

        Without this, a long conversation silently loses its beginning when the
        history window slides. Returns True if a compaction happened.
        """
        threshold = self.settings.memory.compact_after_messages
        if threshold <= 0:
            return False
        live = self.store.count_messages(conversation_id, include_compacted=False)
        if live <= threshold:
            return False

        stale = self.store.pending_compaction(conversation_id, keep=keep)
        if not stale:
            return False

        previous = self.store.get_summary(conversation_id)
        summary = await self._summarize(stale, previous)
        if not summary:
            # Summarizing failed (model down). Leave the messages live rather
            # than dropping them -- a long prompt beats amnesia.
            return False

        self.store.set_summary(conversation_id, summary)
        self.store.mark_compacted([message["id"] for message in stale])
        return True

    async def _summarize(self, messages: list[dict[str, Any]], previous: str) -> str:
        transcript = "\n".join(
            f"{message['role']}: {(message.get('content') or '')[:1500]}"
            for message in messages
            if message.get("content")
        )
        if not transcript.strip():
            return previous
        instruction = (
            "Summarize this conversation excerpt for use as long-term context. "
            "Keep concrete facts, decisions, names, file paths, numbers and open "
            "questions. Drop pleasantries. Write compact prose, no preamble."
        )
        if previous:
            instruction += (
                "\n\nMerge it into the existing summary below, keeping the result "
                "roughly the same length rather than letting it grow forever."
                f"\n\nExisting summary:\n{previous}"
            )
        try:
            summary = await self.backend.complete(
                [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": transcript},
                ],
                model=self.settings.models.fast,
                temperature=0.2,
                max_tokens=600,
            )
        except Exception:
            return ""
        from .protocol import parse_response

        return parse_response(summary).text.strip()

    async def backfill_embeddings(self, batch: int = 64) -> int:
        """Embed any memories stored while the embedding model was unavailable."""
        if not self.enabled:
            return 0
        rows = self.store.db.execute(
            "SELECT id, text FROM memories WHERE embedding IS NULL LIMIT ?", (batch,)
        ).fetchall()
        if not rows:
            return 0
        self._embeddings_ok = True
        try:
            vectors = await self.backend.embed([row["text"] for row in rows])
        except Exception:
            self._embeddings_ok = False
            return 0
        for row, vector in zip(rows, vectors):
            self.store.set_embedding(row["id"], vector)
        return len(rows)
