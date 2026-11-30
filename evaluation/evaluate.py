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
