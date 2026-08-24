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
    archived    INTEGER NOT NULL DEFAULT 0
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
    created_at       REAL NOT NULL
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
        self.db.commit()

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

    def get_messages(self, conversation_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id"
        params: tuple[Any, ...] = (conversation_id,)
        if limit:
            # Take the newest `limit` rows, then restore chronological order.
            query = (
                "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?) ORDER BY id"
            )
            params = (conversation_id, limit)
        rows = self.db.execute(query, params).fetchall()
        return [_row_to_message(row) for row in rows]

    def count_messages(self, conversation_id: str) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        return int(row["n"])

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

        order = np.argsort(-scores)[:limit]
        results = []
        for index in order:
            score = float(scores[index])
            if score < min_similarity:
                continue
            row = keep[index]
            results.append(
                Memory(
                    id=row["id"],
                    text=row["text"],
                    kind=row["kind"],
                    source=row["source"],
                    created_at=row["created_at"],
                    score=score,
                )
            )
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
