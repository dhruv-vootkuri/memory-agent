import math
import os
import sqlite3
import struct
from datetime import datetime, timezone

DB_PATH = os.environ.get("DB_PATH", "memory.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       TEXT NOT NULL,
                content       TEXT NOT NULL,
                category      TEXT NOT NULL,
                embedding     BLOB NOT NULL,
                created_at    TEXT NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0,
                last_accessed TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content, category,
                content='memories', content_rowid='id',
                tokenize='porter'
            )
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content, category)
                VALUES (new.id, new.content, new.category);
            END
            """
        )
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pack_embedding(embedding: list[float]) -> bytes:
    return struct.pack(f"{len(embedding)}f", *embedding)


def _unpack_embedding(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


def save_memory(user_id: str, content: str, category: str, embedding: list[float]) -> dict:
    now = _now()
    conn = _connect()
    try:
        cursor = conn.execute(
            "INSERT INTO memories (user_id, content, category, embedding, created_at, access_count) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (user_id, content, category, _pack_embedding(embedding), now),
        )
        conn.commit()
        return {
            "id": cursor.lastrowid,
            "content": content,
            "category": category,
            "created_at": now,
        }
    finally:
        conn.close()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search_by_vector(user_id: str, query_embedding: list[float], limit: int = 10) -> list[dict]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM memories WHERE user_id = ?", (user_id,)
        ).fetchall()
    finally:
        conn.close()

    scored = []
    for row in rows:
        embedding = _unpack_embedding(row["embedding"])
        score = _cosine_similarity(query_embedding, embedding)
        scored.append({
            "id": row["id"],
            "user_id": row["user_id"],
            "content": row["content"],
            "category": row["category"],
            "created_at": row["created_at"],
            "vector_score": score,
        })

    scored.sort(key=lambda r: r["vector_score"], reverse=True)
    return scored[:limit]


def search_by_bm25(user_id: str, query: str, limit: int = 10) -> list[dict]:
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT m.id, m.user_id, m.content, m.category, m.created_at, memories_fts.rank AS rank
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ? AND m.user_id = ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, user_id, limit),
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "id": row["id"],
            "user_id": row["user_id"],
            "content": row["content"],
            "category": row["category"],
            "created_at": row["created_at"],
            "bm25_score": -row["rank"],
        }
        for row in rows
    ]


def _min_max_normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    range_ = (hi - lo) or 1.0
    return {k: (v - lo) / range_ for k, v in scores.items()}


def hybrid_search(
    user_id: str,
    query: str,
    query_embedding: list[float],
    limit: int = 10,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict]:
    vector_results = search_by_vector(user_id, query_embedding, limit=max(limit * 3, limit))
    bm25_results = search_by_bm25(user_id, query, limit=max(limit * 3, limit))

    by_id: dict[int, dict] = {}
    vector_scores: dict[int, float] = {}
    bm25_scores: dict[int, float] = {}

    for r in vector_results:
        by_id[r["id"]] = r
        vector_scores[r["id"]] = r["vector_score"]
    for r in bm25_results:
        by_id.setdefault(r["id"], r)
        bm25_scores[r["id"]] = r["bm25_score"]

    norm_vector = _min_max_normalize(vector_scores)
    norm_bm25 = _min_max_normalize(bm25_scores)

    merged = []
    for memory_id, base in by_id.items():
        v = norm_vector.get(memory_id, 0.0)
        b = norm_bm25.get(memory_id, 0.0)
        merged.append({
            "id": memory_id,
            "user_id": base["user_id"],
            "content": base["content"],
            "category": base["category"],
            "created_at": base["created_at"],
            "vector_score": vector_scores.get(memory_id, 0.0),
            "bm25_score": bm25_scores.get(memory_id, 0.0),
            "hybrid_score": vector_weight * v + bm25_weight * b,
        })

    merged.sort(key=lambda r: r["hybrid_score"], reverse=True)
    return merged[:limit]
