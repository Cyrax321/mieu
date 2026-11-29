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
        cands = rec.get("candidates", [])
        cand_text = (
            " | ".join(f"{c.get('entity')}:{c.get('relation')}={c.get('value')}" for c in cands[:3])
            if cands
            else "none"
        )
        pair_text = f"Turn: {turn_text} [SEP] Candidate: {cand_text}"
        return {
            "idx": idx,
            "turn_text": turn_text,
            "pair_text": pair_text,
            "is_write": int(rec["is_write"]),
            "salience_label": int(rec.get("salience_label", rec["is_write"])),
            "state_change_label": int(rec.get("state_change_label", rec["is_write"])),
            "state_features": list(rec.get("state_features", [0.0, 0.0, 0.0])),
            "has_conflict": int(rec.get("has_conflict", 0)),
        }


def make_memgate_collator(tokenizer: Any, max_length: int = 1024):
    import torch

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        turns = [b["turn_text"] for b in batch]
        pairs = [b["pair_text"] for b in batch]
        enc_t = tokenizer(
            turns, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        enc_p = tokenizer(
            pairs, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        return {
            "indices": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
