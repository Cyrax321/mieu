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
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class MemGateModel(nn.Module):
    """Multi-task gte-modernbert-base encoder with Stage-1a salience + Stage-1b state gate."""

    def __init__(self, config: MemGateConfig, encoder: nn.Module | None = None) -> None:
        super().__init__()
        self.config = config
        if encoder is not None:
            self.encoder = encoder
        else:
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(
                config.backbone,
                attn_implementation=config.attn_implementation,
                reference_compile=config.reference_compile,
            )

        self.dropout = nn.Dropout(config.projection_dropout)
        self.salience_head = nn.Linear(config.hidden_size, 1)
        self.conflict_head = nn.Linear(config.hidden_size, 1)
        self.state_gate_head = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.embedding_proj = (
            nn.Linear(config.hidden_size, config.embedding_dim)
            if config.use_embedding_proj
            else nn.Identity()
        )

    @property
    def admission_head(self) -> nn.Linear:
        """Backward-compatible alias for salience_head."""
        return self.salience_head

