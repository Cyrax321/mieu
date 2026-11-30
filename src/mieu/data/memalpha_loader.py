"""Loader for Apache-2.0 YuWangX/Memalpha-full with strict domain & contamination filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mieu.data.contamination import ContaminationFirewall
from mieu.schema import MemoryOperation, MemoryOperationBatch

_EXCLUDED_SOURCE_PREFIXES = ("icl_", "lme_")


def is_allowed_memalpha_source(data_source: str | None) -> bool:
    """Exclude icl_* (NLU classification) and lme_* (LongMemEval distribution) rows."""
    if not data_source:
        return True
    src = str(data_source).strip().lower()
    return not src.startswith(_EXCLUDED_SOURCE_PREFIXES)


def _map_memalpha_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert a YuWangX/Memalpha-full row into MemLite SFT format."""
    if not is_allowed_memalpha_source(row.get("data_source")):
        return None

    turn_text = str(
        row.get("turn_text")
        or row.get("text")
        or row.get("prompt")
        or row.get("context")
        or ""
    ).strip()
    if not turn_text:
        return None

    ts = str(row.get("timestamp") or row.get("date") or "2025-01-01")[:10]
    summary = str(row.get("episodic_summary") or row.get("memory") or row.get("summary") or "").strip()
    entity = str(row.get("entity") or "user")
    relation = str(row.get("relation") or "episodic_note")
    value = str(row.get("value") or summary or turn_text[:160])

    op = MemoryOperation(
        op="ADD",
        entity=entity,
        relation=relation,
        value=value,
        t_valid=ts,
        episodic_summary=summary or None,
    )
    batch = MemoryOperationBatch(operations=[op])
    return {
        "conv_id": f"memalpha_{row.get('conv_id', idx)}",
        "turn_idx": int(row.get("turn_idx", 0)),
        "timestamp": ts,
        "turn_text": turn_text[:1024],
        "prev_turns": [],
        "candidates": [],
        "target_json": batch.to_json(),
        "is_write": 1,
        "salience_label": 1,
        "state_change_label": 1,
        "skip_type": None,
        "has_conflict": 0,
        "source": "memalpha",
    }


def load_memalpha_sft(
    max_samples: int = 3000,
    parquet_path: str | Path | None = None,
    firewall: ContaminationFirewall | None = None,
    rows_override: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Load YuWangX/Memalpha-full train split, filter icl_/lme_, and apply 13-gram firewall."""
    if rows_override is not None:
        ds = rows_override
    elif parquet_path and Path(parquet_path).exists():
        from datasets import load_dataset

        ds = load_dataset("parquet", data_files=str(parquet_path), split="train")
    else:
        from datasets import load_dataset

        ds = load_dataset("YuWangX/Memalpha-full", split="train")

    mapped: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        rec = _map_memalpha_row(dict(row), idx)
        if rec is not None:
            mapped.append(rec)
        if max_samples > 0 and len(mapped) >= max_samples:
            break

    if firewall is not None:
        return firewall.filter_examples(mapped, text_key="turn_text")
    return mapped, 0
