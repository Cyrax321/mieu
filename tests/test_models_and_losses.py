"""Tests for MemGate CLS pooling, conflict reranker, losses, ONNX export, Phase B & DPO ref."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from deployment.export_onnx import export_memgate_to_onnx
from mieu.losses import (
    AsymmetricFocalLoss,
    EmbeddingAnchorLoss,
    InfoNCELoss,
    MemGateMultiTaskLoss,
    dpo_with_sft_loss,
)
from mieu.memgate import MemGateConfig, MemGateModel
from mieu.pipeline import MemLitePipeline
from mieu.schema import MemoryAtom, MemoryOperation, MemoryOperationBatch


class _DummyEncoder(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return (torch.tanh(self.proj(self.emb(input_ids))),)


def test_losses_and_dpo_regularization():
    focal = AsymmetricFocalLoss(alpha=0.65, gamma=2.0)
    logits = torch.tensor([2.0, -2.0], requires_grad=True)
