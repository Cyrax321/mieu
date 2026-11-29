"""MemGate-149M v2: State-Conditioned Novelty Gate, Conflict Reranker, and Bi-Encoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mieu.schema import format_gate_input  # noqa: F401 (re-export)


@dataclass
class MemGateConfig:
    """Configuration for MIEU-M1-Nano (MemGate-149M v2)."""

    backbone: str = "Alibaba-NLP/gte-modernbert-base"
    hidden_size: int = 768
    embedding_dim: int = 256
    max_seq_length: int = 1024
    pooling_mode: str = "cls"
    use_embedding_proj: bool = True
    use_conflict_reranker: bool = True
    use_state_conditioned_gate: bool = True
    attn_implementation: str = "sdpa"
    reference_compile: bool = False
    projection_dropout: float = 0.1
    calibrated_threshold: float | None = None
    salience_threshold: float | None = None
    conflict_threshold: float = 0.50


def pool_hidden(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, pooling_mode: str = "cls"
) -> torch.Tensor:
    """Pool token representations using CLS (default for gte-modernbert) or mean pooling."""
    if pooling_mode == "cls":
        return last_hidden_state[:, 0]
