"""On-Policy Verifier-Guided DPO (VO-DPO) Pair Generator for MemCore-600M."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mieu.data.datasets import load_jsonl
from mieu.memcore import MemCoreConfig, MemCoreEngine
from mieu.schema import (
    MemoryAtom,
    parse_memory_operations,
    validate_temporal_consistency,
)


def classify_vodpo_candidate(
    raw_output: str,
    existing_atoms: dict[str, MemoryAtom],
    turn_timestamp: str,
    gold_json: str,
) -> tuple[bool, str | None]:
    """Score one on-policy candidate against verifier & gold transition."""
    try:
        cand_batch = parse_memory_operations(raw_output)
    except ValueError:
        return False, "json_invalid"

    gold_batch = parse_memory_operations(gold_json)
    temp_errs = validate_temporal_consistency(existing_atoms, cand_batch, turn_timestamp)
    if temp_errs:
        joined = " ".join(temp_errs)
        if "duplicates active triple" in joined:
            return False, "duplicate_add"
        if "unknown target_id" in joined or "already-invalidated" in joined:
            return False, "wrong_target_id"
        return False, "json_invalid"

    gold_ops = [op.op for op in gold_batch.operations]
    cand_ops = [op.op for op in cand_batch.operations]

    if "DELETE" in cand_ops and "DELETE" not in gold_ops:
        return False, "hallucinated_delete"
    if "UPDATE" in gold_ops and "UPDATE" not in cand_ops:
        if "ADD" in cand_ops:
            return False, "duplicate_add"
        return False, "missing_update"

    def _sig(batch) -> list[tuple]:
        return [
            (
                o.op,
                o.target_id,
                o.entity.lower(),
                o.relation.lower(),
                o.value.lower(),
                o.t_valid,
            )
            for o in batch.operations
        ]

    if _sig(cand_batch) != _sig(gold_batch):
        if any(o.op == "UPDATE" for o in cand_batch.operations) and any(
            o.op == "UPDATE" for o in gold_batch.operations
        ):
            return False, "wrong_target_id"
        return False, "missing_update"

    return True, None


def build_vodpo_pair(
    rec: dict[str, Any],
    candidates_raw: list[str],
) -> dict[str, Any] | None:
    """Select the worst on-policy error as rejected and gold_json as chosen."""
    existing = {
        (c.get("atom_id") or f"c_{i}"): MemoryAtom(**c)
        for i, c in enumerate(rec.get("candidates", []))
    }
    gold_json = rec["target_json"]
    ts = rec["timestamp"]
