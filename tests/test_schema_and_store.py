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


def test_parse_rejects_malformed_and_invalid_op():
    with pytest.raises(ValueError, match="Malformed JSON"):
        parse_memory_operations("{not json")
    with pytest.raises(ValueError, match="Invalid op"):
        parse_memory_operations('[{"op": "MERGE"}]')
    with pytest.raises(ValueError, match="requires non-empty target_id"):
        parse_memory_operations('[{"op": "UPDATE", "entity": "user", "relation": "r", "value": "v", "t_valid": "2025-01-01"}]')


def test_temporal_consistency_catches_duplicate_and_backwards_update():
    existing = {
        "m1": MemoryAtom(atom_id="m1", entity="user", relation="lives_in", value="Austin", t_valid="2025-02-01")
    }
    dup_batch = MemoryOperationBatch(
        operations=[MemoryOperation(op="ADD", entity="user", relation="lives_in", value="Austin", t_valid="2025-02-10")]
    )
    errs = validate_temporal_consistency(existing, dup_batch, "2025-02-10")
    assert any("duplicates active triple" in e for e in errs)

    backwards_batch = MemoryOperationBatch(
        operations=[
            MemoryOperation(op="UPDATE", target_id="m1", entity="user", relation="lives_in", value="Denver", t_valid="2025-01-01")
        ]
    )
    errs2 = validate_temporal_consistency(existing, backwards_batch, "2025-02-10")
    assert any("precedes target t_valid" in e for e in errs2)


def test_sqlite_store_hybrid_retrieval_and_soft_invalidation():
    store = SQLiteMemoryStore(":memory:", vector_dim=4)
    emb1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    b1 = MemoryOperationBatch(
        operations=[
            MemoryOperation(op="ADD", entity="user", relation="lives_in", value="Austin", t_valid="2025-01-01"),
            MemoryOperation(op="ADD", entity="user", relation="occupation", value="ML Engineer", t_valid="2025-01-01"),
        ]
    )
    ids = store.apply_operations(b1, turn_id="t1", embeddings=[emb1, emb2])
    assert len(ids) == 2

    b2 = MemoryOperationBatch(
        operations=[
            MemoryOperation(
                op="UPDATE",
                target_id=ids[0],
                entity="user",
                relation="lives_in",
                value="Seattle",
                t_valid="2025-04-01",
            )
        ]
    )
    store.apply_operations(b2, turn_id="t2", embeddings=[emb1])

    active = store.list_atoms(active_only=True)
    assert len(active) == 2
    assert {a.value for a in active} == {"Seattle", "ML Engineer"}

    feb = store.query_as_of("2025-02-15")
    assert {a.value for a in feb} == {"Austin", "ML Engineer"}

    hits = store.retrieve("Seattle", query_embedding=emb1, top_k=2, active_only=True)
    assert hits[0].value == "Seattle"
    store.close()


def test_five_step_contradiction_chain():
    res = run_contradiction_chain_test()
    assert all(res.values()), f"Contradiction chain failed: {res}"


def test_bitemporal_historical_query():
    store = SQLiteMemoryStore(":memory:", vector_dim=4)
    emb_live = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cities = [
        ("2025-01-01", "Austin"),
        ("2025-02-01", "Denver"),
        ("2025-03-01", "Chicago"),
        ("2025-04-01", "Boston"),
        ("2025-05-01", "Seattle"),
    ]
    prev_id = None
    for idx, (ts, city) in enumerate(cities):
        op = (
            MemoryOperation(op="ADD", entity="user", relation="lives_in", value=city, t_valid=ts)
            if idx == 0
            else MemoryOperation(
                op="UPDATE", target_id=prev_id, entity="user", relation="lives_in", value=city, t_valid=ts
            )
        )
        prev_id = store.apply_operations(
            MemoryOperationBatch(operations=[op]), turn_id=f"t{idx}", embeddings=[emb_live]
        )[0]

    results = store.query_memory("Where did I live before Seattle?", query_embedding=emb_live, top_k=8)
    joined = "\n".join(results)
    assert "[ACTIVE since 2025-05-01] user | lives_in | Seattle" in joined
    assert "[SUPERSEDED 2025-01-01 to 2025-02-01] user | lives_in | Austin" in joined

    lex_hits = store.retrieve("Where did I live before Seattle?", query_embedding=None, top_k=8, include_superseded=True)
    assert any(a.relation == "lives_in" and a.value == "Austin" for a in lex_hits)
    assert any(a.relation == "lives_in" and a.value == "Seattle" for a in lex_hits)
    store.close()


def test_fts5_punctuation_sanitization():
    store = SQLiteMemoryStore(":memory:", vector_dim=4)
    store.add_atom(
        MemoryAtom(
            entity="user",
            relation="lives_in",
            value="Seattle",
            t_valid="2025-01-01",
            episodic_summary="Moved to Seattle for work.",
        )
    )
    hits = store.retrieve('?"\':-*()^ AND OR NOT NEAR Seattle?', top_k=5, include_superseded=True)
    assert len(hits) == 1
    assert hits[0].value == "Seattle"
    hits_empty = store.retrieve('?"\':-*()^ AND OR NOT', top_k=5)
    assert isinstance(hits_empty, list)
    store.close()


def test_state_conditioned_gate_skips_redundant_fact():
    class _StubGate:
        def score_turn(self, gate_input: str):
            return 0.90, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def score_conflict(self, gate_input: str, cand_text: str):
            return 0.05

        def score_state_change(self, z):
            return 0.12

    class _StubCore:
        def consolidate(self, *args, **kwargs):
            raise AssertionError("MemCore should NOT be called on redundant_fact NOOP!")

    pipe = MemLitePipeline(
        gate=_StubGate(),
        core=_StubCore(),
        admission_threshold=0.50,
        salience_threshold=0.50,
        use_state_conditioned_gate=True,
    )
    pipe.store.add_atom(
        MemoryAtom(entity="user", relation="lives_in", value="Seattle", t_valid="2025-01-01"),
        embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    res = pipe.ingest_turn("Yeah, living in Seattle is great", "2025-03-01")
    assert res.skipped_by_gate is True
    assert res.skip_reason == "redundant_fact"
    assert res.core_ms == 0.0
    assert pipe.skipped_redundant_fact == 1


def test_retrieval_ranking_metrics():
    ret = ["d2", "d1", "d3", "d4"]
    gold = {"d1", "d4"}
    assert recall_at_k(ret, gold, 1) == 0.0
    assert recall_at_k(ret, gold, 2) == 1.0
    assert precision_at_k(ret, gold, 2) == 0.5
    assert reciprocal_rank(ret, gold) == 0.5
    assert abs(average_precision(ret, gold) - 0.5) < 1e-6
    assert 0.0 < ndcg_at_k(ret, gold, 4) < 1.0
