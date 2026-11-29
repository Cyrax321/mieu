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
        self, finetuned_cls: torch.Tensor, frozen_teacher_cls: torch.Tensor
    ) -> torch.Tensor:
        cos = F.cosine_similarity(finetuned_cls, frozen_teacher_cls.detach(), dim=-1)
        return (1.0 - cos).mean()


class MemGateMultiTaskLoss(nn.Module):
    """Combined multi-task loss for MemGate-149M v2 (salience + state_gate + conflict + anchor)."""

    def __init__(
        self,
        focal_alpha: float = 0.65,
        focal_gamma: float = 2.0,
        infonce_temp: float = 0.05,
        w_admission: float = 1.0,
        w_state_gate: float = 1.0,
        w_conflict: float = 0.5,
        w_retrieval: float = 0.5,
        anchor_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.admission_loss = AsymmetricFocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.state_gate_loss = AsymmetricFocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.conflict_loss = nn.BCEWithLogitsLoss()
        self.retrieval_loss = InfoNCELoss(temperature=infonce_temp)
        self.anchor_loss = EmbeddingAnchorLoss()
        self.w_admission = w_admission
        self.w_state_gate = w_state_gate
        self.w_conflict = w_conflict
        self.w_retrieval = w_retrieval
        self.anchor_weight = anchor_weight

    def forward(
        self,
        admission_logits: torch.Tensor,
        admission_targets: torch.Tensor,
        conflict_logits: torch.Tensor | None = None,
        conflict_targets: torch.Tensor | None = None,
        query_embs: torch.Tensor | None = None,
        pos_embs: torch.Tensor | None = None,
        state_gate_logits: torch.Tensor | None = None,
        state_change_targets: torch.Tensor | None = None,
        cls_hidden: torch.Tensor | None = None,
        teacher_cls_hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_adm = self.admission_loss(admission_logits, admission_targets)
        total = self.w_admission * l_adm
        losses: dict[str, torch.Tensor] = {"salience_loss": l_adm}

        if state_gate_logits is not None and state_change_targets is not None:
            l_sg = self.state_gate_loss(state_gate_logits, state_change_targets)
            total = total + self.w_state_gate * l_sg
            losses["state_gate_loss"] = l_sg

        if conflict_logits is not None and conflict_targets is not None:
            l_conf = self.conflict_loss(conflict_logits, conflict_targets.float())
            total = total + self.w_conflict * l_conf
            losses["conflict_loss"] = l_conf

        if query_embs is not None and pos_embs is not None and query_embs.size(0) > 1:
            l_ret = self.retrieval_loss(query_embs, pos_embs)
            total = total + self.w_retrieval * l_ret
            losses["retrieval_loss"] = l_ret

        if cls_hidden is not None and teacher_cls_hidden is not None and self.anchor_weight > 0:
            l_anc = self.anchor_loss(cls_hidden, teacher_cls_hidden)
            total = total + self.anchor_weight * l_anc
            losses["anchor_loss"] = l_anc

        losses["total_loss"] = total
        return losses


def dpo_with_sft_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    chosen_nll_loss: torch.Tensor,
    beta: float = 0.1,
    sft_reg_lambda: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Contrastive DPO loss with auxiliary SFT NLL regularization to prevent schema drift."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)
    dpo_loss = -F.logsigmoid(logits).mean()
    total_loss = dpo_loss + sft_reg_lambda * chosen_nll_loss

    with torch.no_grad():
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
        reward_acc = (chosen_rewards > rejected_rewards).float().mean()

    return {
        "total_loss": total_loss,
        "dpo_loss": dpo_loss,
        "sft_reg_loss": chosen_nll_loss,
        "reward_accuracy": reward_acc,
    }
