"""MemCore-600M: Atomic bi-temporal memory consolidator (Qwen3-0.6B, non-thinking mode)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

from mieu.schema import MemoryAtom, MemoryOperationBatch, parse_memory_operations


@dataclass
class MemCoreConfig:
    """Configuration for MemCore-600M."""

    backbone: str = "Qwen/Qwen3-0.6B"
    max_seq_length: int = 2048
    max_new_tokens: int = 320
    enable_thinking: bool = False
    temperature: float = 0.0


SYSTEM_PROMPT = (
    "You are MemCore, a bi-temporal memory consolidation engine. "
    "Given a user turn, session timestamp, and retrieved candidate memories, "
    "output ONLY a JSON array of atomic memory operations (ADD, UPDATE, DELETE, NOOP) "
    "using the E-R-V-T schema: "
    '[{"op": "ADD|UPDATE|DELETE|NOOP", "target_id": "<id or null>", '
    '"entity": "...", "relation": "...", "value": "...", '
    '"t_valid": "YYYY-MM-DD", "t_invalid": null}]. '
    "Use UPDATE (setting target_id) to supersede changed facts while preserving orthogonal attributes. "
