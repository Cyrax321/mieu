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
                        entity=op.entity,
                        relation=op.relation,
                        value=op.value,
                        t_valid=op.t_valid,
                        t_invalid=op.t_invalid,
                        source_turn_id=turn_id,
                        episodic_summary=op.episodic_summary,
                    ),
                    embedding=emb,
                )
                created_ids.append(aid)
            elif op.op == "UPDATE":
                if op.target_id:
                    self.invalidate_atom(op.target_id, op.t_valid)
                aid = self.add_atom(
                    MemoryAtom(
                        entity=op.entity,
                        relation=op.relation,
                        value=op.value,
                        t_valid=op.t_valid,
                        t_invalid=None,
                        source_turn_id=turn_id,
                        episodic_summary=op.episodic_summary,
                    ),
                    embedding=emb,
                )
                created_ids.append(aid)
            elif op.op == "DELETE":
                if op.target_id:
                    inv_ts = op.t_invalid or op.t_valid or "9999-12-31"
                    self.invalidate_atom(op.target_id, inv_ts)
        return created_ids

    def _row_to_atom(self, row: sqlite3.Row) -> MemoryAtom:
        return MemoryAtom(
            atom_id=row["atom_id"],
            entity=row["entity"],
            relation=row["relation"],
            value=row["value"],
            t_valid=row["t_valid"],
            t_invalid=row["t_invalid"],
            source_turn_id=row["source_turn_id"],
            episodic_summary=row["episodic_summary"],
        )

    def list_atoms(self, active_only: bool = True) -> list[MemoryAtom]:
        cur = self.conn.cursor()
        if active_only:
            rows = cur.execute("SELECT * FROM atoms WHERE t_invalid IS NULL").fetchall()
        else:
            rows = cur.execute("SELECT * FROM atoms").fetchall()
        return [self._row_to_atom(r) for r in rows]

    def query_as_of(self, as_of_date: str) -> list[MemoryAtom]:
        """Return all atoms valid at a specific point in time."""
        cur = self.conn.cursor()
        rows = cur.execute(
            """
            SELECT * FROM atoms
            WHERE t_valid <= ? AND (t_invalid IS NULL OR t_invalid > ?)
            """,
            (as_of_date, as_of_date),
        ).fetchall()
        return [self._row_to_atom(r) for r in rows]

    def retrieve_with_scores(
        self,
        query: str,
        query_embedding: np.ndarray | None = None,
        top_k: int = 8,
        include_superseded: bool = False,
    ) -> list[tuple[MemoryAtom, float]]:
        """Hybrid BM25 (FTS5) + Dense Cosine retrieval returning (MemoryAtom, norm_rrf_score)."""
        cur = self.conn.cursor()
        active_only = not include_superseded
        where_active = "AND a.t_invalid IS NULL" if active_only else ""

        bm25_ranks: dict[str, int] = {}
        fts_query = sanitize_fts5_query(query)
        if fts_query:
            rows = cur.execute(
                f"""
                SELECT f.atom_id, bm25(atoms_fts) AS score
                FROM atoms_fts f
                JOIN atoms a ON a.atom_id = f.atom_id
                WHERE atoms_fts MATCH ? {where_active}
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_query, top_k * 3),
            ).fetchall()
            for rank, row in enumerate(rows, start=1):
                bm25_ranks[row["atom_id"]] = rank

        dense_ranks: dict[str, int] = {}
        if query_embedding is not None:
            q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm
            sql = "SELECT atom_id, embedding FROM atoms WHERE embedding IS NOT NULL"
            if active_only:
                sql += " AND t_invalid IS NULL"
            emb_rows = cur.execute(sql).fetchall()
            scored: list[tuple[float, str]] = []
            for row in emb_rows:
                vec = self._deserialize_emb(row["embedding"])
                if vec is not None and vec.shape == q_vec.shape:
                    scored.append((float(np.dot(q_vec, vec)), row["atom_id"]))
            scored.sort(key=lambda x: x[0], reverse=True)
            for rank, (_, aid) in enumerate(scored[: top_k * 3], start=1):
                dense_ranks[aid] = rank

        all_ids = set(bm25_ranks) | set(dense_ranks)
        if not all_ids:
            fallback = self.list_atoms(active_only=active_only)[:top_k]
            return [(a, 0.0) for a in fallback]

        rrf_scores: list[tuple[float, str]] = []
        max_possible = (self.bm25_weight + self.dense_weight) / (self.rrf_k + 1)
        for aid in all_ids:
            score = 0.0
            if aid in bm25_ranks:
                score += self.bm25_weight / (self.rrf_k + bm25_ranks[aid])
            if aid in dense_ranks:
                score += self.dense_weight / (self.rrf_k + dense_ranks[aid])
            norm_score = min(1.0, score / max(1e-9, max_possible))
            rrf_scores.append((norm_score, aid))
        rrf_scores.sort(key=lambda x: x[0], reverse=True)

        top_pairs = rrf_scores[:top_k]
        top_ids = [aid for _, aid in top_pairs]
        placeholders = ",".join("?" for _ in top_ids)
        rows_by_id = {
            r["atom_id"]: self._row_to_atom(r)
            for r in cur.execute(
                f"SELECT * FROM atoms WHERE atom_id IN ({placeholders})", top_ids
            ).fetchall()
        }
        return [(rows_by_id[aid], sc) for sc, aid in top_pairs if aid in rows_by_id]

    def retrieve(
        self,
        query: str,
        query_embedding: np.ndarray | None = None,
        top_k: int = 8,
        include_superseded: bool = False,
        active_only: bool | None = None,
    ) -> list[MemoryAtom]:
        """Hybrid BM25 (FTS5) + Dense Cosine retrieval fused via RRF (k=60)."""
        if active_only is not None:
            include_superseded = not active_only
        return [
            atom
            for atom, _ in self.retrieve_with_scores(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k,
                include_superseded=include_superseded,
            )
        ]

    def query_memory(
        self,
        query_text: str,
        query_embedding: np.ndarray | None = None,
        top_k: int = 8,
    ) -> list[str]:
        """Bi-temporal query-time retrieval formatting active & superseded facts for answerers."""
        atoms = self.retrieve(
            query=query_text,
            query_embedding=query_embedding,
            top_k=top_k,
            include_superseded=True,
        )
        formatted: list[str] = []
        for atom in atoms:
            if atom.t_invalid is None:
                prefix = f"[ACTIVE since {atom.t_valid}]"
            else:
                prefix = f"[SUPERSEDED {atom.t_valid} to {atom.t_invalid}]"
            line = f"{prefix} {atom.entity} | {atom.relation} | {atom.value}"
            if atom.episodic_summary:
                line += f" | {atom.episodic_summary}"
            formatted.append(line)
        return formatted

    def total_compact_chars(self) -> int:
        """Total character count of stored compact E-R-V-T atoms."""
        return sum(len(a.to_compact_str()) for a in self.list_atoms(active_only=False))
