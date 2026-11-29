"""Training loss functions for MIEU-M1-Nano (MemGate-149M v2) and MemCore-600M."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricFocalLoss(nn.Module):
    """Binary focal loss with asymmetric alpha to penalize false negatives heavily."""

    def __init__(self, alpha: float = 0.65, gamma: float = 2.0) -> None:
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * (1.0 - p_t).pow(self.gamma)
        return (focal_weight * bce).mean()


class InfoNCELoss(nn.Module):
    """In-batch MultipleNegativesRankingLoss for dense retrieval."""

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, query_embs: torch.Tensor, pos_embs: torch.Tensor) -> torch.Tensor:
        q = F.normalize(query_embs, p=2, dim=-1)
        p = F.normalize(pos_embs, p=2, dim=-1)
        logits = torch.matmul(q, p.T) / self.temperature
        labels = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits, labels)


class EmbeddingAnchorLoss(nn.Module):
    """Cosine anchor loss keeping fine-tuned 768-d CLS aligned with frozen pretrained teacher."""

    def forward(
