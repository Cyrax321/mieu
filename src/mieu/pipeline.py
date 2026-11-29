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
