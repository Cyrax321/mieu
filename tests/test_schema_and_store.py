"""Unit and integration tests for E-R-V-T schema, SQLiteMemoryStore, and retrieval metrics."""

import numpy as np
import pytest

from evaluation.evaluate import run_contradiction_chain_test
from evaluation.metrics import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from mieu.pipeline import MemLitePipeline
from mieu.schema import (
    MemoryAtom,
    MemoryOperation,
    MemoryOperationBatch,
    parse_memory_operations,
    validate_temporal_consistency,
)
from mieu.store import SQLiteMemoryStore


def test_parse_valid_operations_and_strip_think_tags():
    raw = '<think>reasoning</think>\n[{"op": "ADD", "entity": "user", "relation": "lives_in", "value": "Seattle", "t_valid": "2025-03-01"}]'
    batch = parse_memory_operations(raw)
    assert len(batch.operations) == 1
    op = batch.operations[0]
    assert op.op == "ADD"
    assert op.value == "Seattle"
    assert op.t_valid == "2025-03-01"

