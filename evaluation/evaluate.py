"""Unified MIEU evaluation & robustness suite (validation, contradiction chain, LoCoMo)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.metrics import audn_macro_f1, latency_percentiles, token_f1
from mieu.pipeline import MemLitePipeline
from mieu.schema import MemoryOperation, MemoryOperationBatch, parse_memory_operations
from mieu.store import SQLiteMemoryStore


def run_contradiction_chain_test(pipeline: MemLitePipeline | None = None) -> dict[str, bool]:
    """Adversarial 5-step update chain verifying soft invalidation & point-in-time recall."""
    store = pipeline.store if pipeline else SQLiteMemoryStore()
    cities = [
        ("2025-01-01", "Austin"),
        ("2025-02-01", "Seattle"),
        ("2025-03-01", "Chicago"),
        ("2025-04-01", "Denver"),
        ("2025-05-01", "Boston"),
    ]
    prev_id: str | None = None
    for idx, (ts, city) in enumerate(cities):
        if idx == 0:
            batch = MemoryOperationBatch(
                operations=[
                    MemoryOperation(
                        op="ADD", entity="user", relation="lives_in", value=city, t_valid=ts
                    )
                ]
            )
        else:
            batch = MemoryOperationBatch(
                operations=[
                    MemoryOperation(
                        op="UPDATE",
                        target_id=prev_id,
