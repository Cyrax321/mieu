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
