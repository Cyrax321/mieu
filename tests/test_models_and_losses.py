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
    targets = torch.tensor([1.0, 0.0])
    loss = focal(logits, targets)
    loss.backward()
    assert logits.grad is not None

    infonce = InfoNCELoss(temperature=0.05)
    q = torch.randn(4, 16)
    p = torch.randn(4, 16)
    assert infonce(q, p).item() > 0.0

    mt = MemGateMultiTaskLoss()
    out = mt(
        admission_logits=torch.randn(4),
        admission_targets=torch.tensor([1, 0, 1, 0]),
        conflict_logits=torch.randn(4),
        conflict_targets=torch.tensor([0, 0, 1, 0]),
        query_embs=q,
        pos_embs=p,
    )
    assert "total_loss" in out

    dpo = dpo_with_sft_loss(
        policy_chosen_logps=torch.tensor([-1.0, -1.2]),
        policy_rejected_logps=torch.tensor([-3.0, -2.5]),
        ref_chosen_logps=torch.tensor([-1.5, -1.5]),
        ref_rejected_logps=torch.tensor([-1.5, -1.5]),
        chosen_nll_loss=torch.tensor(0.5),
    )
    assert dpo["reward_accuracy"].item() == 1.0


def test_memgate_cls_pooling_and_conflict_reranker(tmp_path):
    cfg = MemGateConfig(
        backbone="dummy",
