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
