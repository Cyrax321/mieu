"""End-to-end MIEU-M1-Mini two-stage memory ingestion & retrieval pipeline."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from mieu.schema import MemoryAtom, MemoryOperation, MemoryOperationBatch, format_gate_input
from mieu.store import SQLiteMemoryStore


class GateProtocol(Protocol):
    """Protocol for Stage-1a/1b/1.5 MIEU-M1-Nano (PyTorch or ONNX)."""

    def score_turn(self, gate_input: str) -> tuple[float, np.ndarray]:
        ...


class ConsolidatorProtocol(Protocol):
    """Protocol for Stage-2 MemCore (Transformers, GGUF, or ONNX)."""

    def consolidate(
        self,
        turn_text: str,
        timestamp: str,
        candidates: list[MemoryAtom],
        short_context: str = "",
        candidate_conflict_probs: Sequence[float] | None = None,
    ) -> MemoryOperationBatch:
        ...


@dataclass
class IngestResult:
    skipped_by_gate: bool
    write_prob: float
    created_atom_ids: list[str]
    operations: list[MemoryOperation]
    gate_ms: float
    rerank_ms: float
    core_ms: float
    total_ms: float
    skip_reason: str | None = None
    salience_prob: float | None = None
    state_change_prob: float | None = None
    reranked_candidates: list[tuple[MemoryAtom, float]] | None = None


class MemLitePipeline:
    """Decoupled MIEU-M1-Nano (Salience + State Gate + Conflict Rerank) + SQLite + MemCore-600M."""

    def __init__(
        self,
        gate: GateProtocol,
        core: ConsolidatorProtocol,
        store: SQLiteMemoryStore | None = None,
        admission_threshold: float | None = None,
        salience_threshold: float | None = None,
        use_conflict_reranker: bool = True,
        use_state_conditioned_gate: bool = True,
        rrf_retrieve_k: int = 12,
        top_k_candidates: int = 5,
        rerank_rrf_weight: float = 0.7,
        rerank_conflict_weight: float = 0.3,
    ) -> None:
        self.gate = gate
        self.core = core
        self.store = store or SQLiteMemoryStore()

        gate_cfg = getattr(gate, "config", None)
        gate_cal = getattr(gate_cfg, "calibrated_threshold", None) if gate_cfg is not None else None
        gate_sal = getattr(gate_cfg, "salience_threshold", None) if gate_cfg is not None else None

        if admission_threshold is not None:
            self.admission_threshold = admission_threshold
        elif gate_cal is not None:
            self.admission_threshold = float(gate_cal)
        else:
            self.admission_threshold = 0.50

        if salience_threshold is not None:
            self.salience_threshold = salience_threshold
        elif gate_sal is not None:
            self.salience_threshold = float(gate_sal)
        else:
            self.salience_threshold = self.admission_threshold

        self.use_conflict_reranker = use_conflict_reranker
        self.use_state_conditioned_gate = use_state_conditioned_gate
        self.rrf_retrieve_k = rrf_retrieve_k
        self.top_k_candidates = top_k_candidates
        self.rerank_rrf_weight = rerank_rrf_weight
        self.rerank_conflict_weight = rerank_conflict_weight

        self._recent_turns: deque[str] = deque(maxlen=2)

        self.total_turns = 0
        self.skipped_turns = 0
        self.skipped_low_salience = 0
        self.skipped_redundant_fact = 0
        self.raw_chars_ingested = 0

    def _score_conflict(self, gate_input: str, candidate: MemoryAtom) -> float:
        scorer = getattr(self.gate, "score_conflict", None)
        if callable(scorer):
            cand_text = f"{candidate.entity} | {candidate.relation} | {candidate.value}"
            return float(scorer(gate_input, cand_text))
        return 0.0

    def _score_state_change(
        self,
        salience_prob: float,
        max_dense_sim: float,
        max_conflict_prob: float,
        sim_gap: float,
    ) -> float:
        scorer = getattr(self.gate, "score_state_change", None)
        if callable(scorer):
            p = min(max(salience_prob, 1e-6), 1.0 - 1e-6)
            sal_logit = math.log(p / (1.0 - p))
            return float(scorer([sal_logit, max_dense_sim, max_conflict_prob, sim_gap]))
        return salience_prob

    def ingest_turn(
        self,
        turn_text: str,
        timestamp: str,
        turn_id: str | None = None,
        short_context: str = "",
    ) -> IngestResult:
        """Process one turn through Stage 1a (Salience) -> Stage 1b (State Gate) -> Stage 2 (MemCore)."""
        t0 = time.perf_counter()
        self.total_turns += 1
        self.raw_chars_ingested += len(turn_text)

        prev_list = list(self._recent_turns)
        gate_input = format_gate_input(turn_text, timestamp, prev_turns=prev_list)
        salience_prob, turn_emb = self.gate.score_turn(gate_input)
        t_gate = (time.perf_counter() - t0) * 1000.0
        self._recent_turns.append(turn_text.strip())

        if salience_prob < self.salience_threshold:
            self.skipped_turns += 1
            self.skipped_low_salience += 1
            total_ms = (time.perf_counter() - t0) * 1000.0
            return IngestResult(
                skipped_by_gate=True,
                write_prob=salience_prob,
                created_atom_ids=[],
                operations=[MemoryOperation(op="NOOP")],
                gate_ms=t_gate,
                rerank_ms=0.0,
                core_ms=0.0,
                total_ms=total_ms,
                skip_reason="low_salience",
                salience_prob=salience_prob,
                state_change_prob=None,
            )

        t_rerank_start = time.perf_counter()
        retrieve_k = (
            self.rrf_retrieve_k
            if (self.use_conflict_reranker or self.use_state_conditioned_gate)
            else self.top_k_candidates
        )
        scored_cands = self.store.retrieve_with_scores(
            query=turn_text,
            query_embedding=turn_emb,
            top_k=retrieve_k,
            include_superseded=False,
        )

        reranked: list[tuple[float, MemoryAtom, float, float]] = []
        if scored_cands:
            for atom, rrf_norm in scored_cands:
                c_prob = self._score_conflict(gate_input, atom) if self.use_conflict_reranker else 0.0
                combined = self.rerank_rrf_weight * rrf_norm + self.rerank_conflict_weight * c_prob
                reranked.append((combined, atom, c_prob, rrf_norm))
            reranked.sort(key=lambda x: x[0], reverse=True)

            max_dense_sim = max(r[3] for r in reranked)
            sims_sorted = sorted((r[3] for r in reranked), reverse=True)
            sim_gap = sims_sorted[0] - sims_sorted[1] if len(sims_sorted) > 1 else sims_sorted[0]
            max_conflict_prob = max(r[2] for r in reranked)
        else:
            max_dense_sim = 0.0
            sim_gap = 0.0
            max_conflict_prob = 0.0

        state_change_prob = (
            self._score_state_change(salience_prob, max_dense_sim, max_conflict_prob, sim_gap)
            if self.use_state_conditioned_gate
            else salience_prob
        )
        t_rerank = (time.perf_counter() - t_rerank_start) * 1000.0

        if self.use_state_conditioned_gate and state_change_prob < self.admission_threshold:
            self.skipped_turns += 1
            self.skipped_redundant_fact += 1
            total_ms = (time.perf_counter() - t0) * 1000.0
            return IngestResult(
                skipped_by_gate=True,
                write_prob=state_change_prob,
                created_atom_ids=[],
                operations=[MemoryOperation(op="NOOP")],
                gate_ms=t_gate,
                rerank_ms=t_rerank,
                core_ms=0.0,
                total_ms=total_ms,
                skip_reason="redundant_fact",
                salience_prob=salience_prob,
                state_change_prob=state_change_prob,
            )

        top_reranked = reranked[: self.top_k_candidates]
        candidates = [r[1] for r in top_reranked]
        conflict_probs = [r[2] for r in top_reranked] if self.use_conflict_reranker and top_reranked else None

        t1 = time.perf_counter()
        ctx_str = short_context or " | ".join(prev_list)
        batch = self.core.consolidate(
            turn_text=turn_text,
            timestamp=timestamp,
            candidates=candidates,
            short_context=ctx_str,
            candidate_conflict_probs=conflict_probs,
        )
        t_core = (time.perf_counter() - t1) * 1000.0

        op_embs = [turn_emb for _ in batch.operations]
        created_ids = self.store.apply_operations(batch, turn_id=turn_id, embeddings=op_embs)
        total_ms = (time.perf_counter() - t0) * 1000.0

        return IngestResult(
            skipped_by_gate=False,
            write_prob=state_change_prob,
            created_atom_ids=created_ids,
            operations=batch.operations,
            gate_ms=t_gate,
            rerank_ms=t_rerank,
            core_ms=t_core,
            total_ms=total_ms,
            skip_reason=None,
            salience_prob=salience_prob,
            state_change_prob=state_change_prob,
            reranked_candidates=(
                list(zip(candidates, conflict_probs)) if conflict_probs is not None else None
            ),
        )

    def retrieve_memories(self, query: str, top_k: int = 8) -> list[str]:
        """Bi-temporal query-time retrieval formatting active & superseded memories."""
        _, q_emb = self.gate.score_turn(format_gate_input(query, ""))
        return self.store.query_memory(query_text=query, query_embedding=q_emb, top_k=top_k)

    @property
    def skip_rate(self) -> float:
        return self.skipped_turns / max(1, self.total_turns)

    @property
    def compression_ratio(self) -> float:
        if self.raw_chars_ingested == 0:
            return 0.0
        stored = self.store.total_compact_chars()
        return max(0.0, 1.0 - (stored / self.raw_chars_ingested))
