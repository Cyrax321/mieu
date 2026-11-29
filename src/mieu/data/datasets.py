"""PyTorch Dataset classes, collators, and conversation-level splits."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from mieu.memcore import format_chat_messages
from mieu.schema import MemoryAtom, format_gate_input


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def split_by_conversation(
    records: list[dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = 42,
    conv_key: str = "conv_id",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strict conversation-level split (zero persona/turn leakage between train and val)."""
    conv_ids = sorted({str(r[conv_key]) for r in records})
    rng = random.Random(seed)
    rng.shuffle(conv_ids)
    n_val = max(1, int(len(conv_ids) * val_ratio)) if len(conv_ids) > 1 else 0
    val_set = set(conv_ids[:n_val])
    train_recs = [r for r in records if str(r[conv_key]) not in val_set]
    val_recs = [r for r in records if str(r[conv_key]) in val_set]
    return train_recs, val_recs


class MemGateDataset:
    """Dataset for MemGate-149M multi-task training (admission + conflict + retrieval)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 1024,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        turn_text = format_gate_input(
            rec["turn_text"],
            rec.get("timestamp", ""),
            prev_turns=rec.get("prev_turns"),
        )
