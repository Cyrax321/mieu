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
