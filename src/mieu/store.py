"""Embedded SQLite FTS5 + Dense Cosine Hybrid Memory Store with Bi-Temporal Support."""

from __future__ import annotations

import re
import sqlite3
import uuid
from pathlib import Path
from typing import Sequence

import numpy as np

from mieu.schema import MemoryAtom, MemoryOperationBatch

_FTS5_STRIP_RE = re.compile(r'[?:"\-\*\(\)\^\']+')
_FTS5_BOOL_OPS = {"AND", "OR", "NOT", "NEAR"}


def sanitize_fts5_query(text: str) -> str:
    """Sanitize raw natural-language text into a safe FTS5 MATCH expression."""
    cleaned = _FTS5_STRIP_RE.sub(" ", text)
    tokens: list[str] = []
    for raw in cleaned.split():
        tok = "".join(ch for ch in raw if ch.isalnum() or ch == "_")
        if not tok or tok.upper() in _FTS5_BOOL_OPS:
            continue
        tokens.append(f'"{tok}"')
        if len(tokens) >= 16:
            break
    return " OR ".join(tokens)


class SQLiteMemoryStore:
    """Zero-dependency local hybrid store (SQLite FTS5 BM25 + dense cosine + RRF)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        vector_dim: int = 256,
        rrf_k: int = 60,
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
    ) -> None:
        self.db_path = str(db_path)
        self.vector_dim = vector_dim
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS atoms (
                atom_id TEXT PRIMARY KEY,
                entity TEXT NOT NULL,
                relation TEXT NOT NULL,
                value TEXT NOT NULL,
                t_valid TEXT NOT NULL,
                t_invalid TEXT,
                source_turn_id TEXT,
                episodic_summary TEXT,
                embedding BLOB
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS atoms_fts USING fts5(
                atom_id UNINDEXED,
                entity,
                relation,
                value,
                episodic_summary,
                tokenize='porter unicode61'
            )
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS atoms_au AFTER UPDATE ON atoms BEGIN
                DELETE FROM atoms_fts WHERE atom_id = old.atom_id;
                INSERT INTO atoms_fts (atom_id, entity, relation, value, episodic_summary)
                VALUES (
                    new.atom_id,
                    new.entity,
                    REPLACE(new.relation, '_', ' ') || ' ' || new.relation,
                    new.value,
                    COALESCE(new.episodic_summary, '')
                );
            END;
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _serialize_emb(self, emb: np.ndarray | None) -> bytes | None:
        if emb is None:
            return None
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr.tobytes()

    def _deserialize_emb(self, blob: bytes | None) -> np.ndarray | None:
        if blob is None:
            return None
        return np.frombuffer(blob, dtype=np.float32)

    def add_atom(self, atom: MemoryAtom, embedding: np.ndarray | None = None) -> str:
        """Insert a new MemoryAtom into SQLite and FTS5 index (including episodic_summary)."""
        atom_id = atom.atom_id or f"m_{uuid.uuid4().hex[:10]}"
        atom.atom_id = atom_id
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO atoms (
                atom_id, entity, relation, value, t_valid, t_invalid,
                source_turn_id, episodic_summary, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                atom_id,
                atom.entity,
                atom.relation,
                atom.value,
                atom.t_valid,
                atom.t_invalid,
                atom.source_turn_id,
                atom.episodic_summary,
                self._serialize_emb(embedding),
            ),
        )
        rel_indexed = (
            f"{atom.relation.replace('_', ' ')} {atom.relation}"
            if "_" in atom.relation
            else atom.relation
        )
        cur.execute(
            """
            INSERT INTO atoms_fts (atom_id, entity, relation, value, episodic_summary)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                atom_id,
                atom.entity,
                rel_indexed,
                atom.value,
                atom.episodic_summary or "",
            ),
        )
        self.conn.commit()
        return atom_id

    def invalidate_atom(self, atom_id: str, t_invalid: str) -> bool:
        """Soft-invalidate an atom by setting t_invalid (preserves history)."""
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE atoms SET t_invalid = ? WHERE atom_id = ? AND t_invalid IS NULL",
            (t_invalid, atom_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def apply_operations(
        self,
        batch: MemoryOperationBatch,
        turn_id: str | None = None,
        embeddings: Sequence[np.ndarray | None] | None = None,
    ) -> list[str]:
        """Apply AUDN operations atomically, returning newly created atom IDs."""
        created_ids: list[str] = []
        for idx, op in enumerate(batch.operations):
            if op.op == "NOOP":
                continue
            emb = embeddings[idx] if embeddings and idx < len(embeddings) else None
            if op.op == "ADD":
                aid = self.add_atom(
                    MemoryAtom(
