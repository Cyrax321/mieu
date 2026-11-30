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
        hidden_size=32,
        embedding_dim=16,
        max_seq_length=64,
        pooling_mode="cls",
        use_embedding_proj=True,
        calibrated_threshold=0.42,
    )
    enc = _DummyEncoder(vocab_size=128, hidden_size=32)
    model = MemGateModel(cfg, encoder=enc)

    ids = torch.randint(0, 128, (2, 12))
    mask = torch.ones((2, 12), dtype=torch.long)
    out = model(ids, mask, conflict_input_ids=ids, conflict_attention_mask=mask)
    assert out["admission_logit"].shape == (2,)
    assert out["embedding"].shape == (2, 16)
    assert out["conflict_logit"].shape == (2,)

    stats = export_memgate_to_onnx(model, tmp_path / "onnx_out", seq_len=12, quantize_int8=True)
    assert stats["prob_max_abs_diff"] < 0.05
    assert stats["conflict_max_abs_diff"] < 0.05
    assert stats["embedding_cosine_sim"] > 0.95

    captured = {}

    class _StubGate:
        config = cfg

        def score_turn(self, gate_input: str):
            return 0.9, np.ones(16, dtype=np.float32)

        def score_conflict(self, gate_input: str, cand_text: str):
            return 0.88 if "Austin" in cand_text else 0.05

    class _StubCore:
        def consolidate(self, turn_text, timestamp, candidates, short_context="", candidate_conflict_probs=None):
            captured["probs"] = candidate_conflict_probs
            captured["cands"] = candidates
            return MemoryOperationBatch(
                operations=[
                    MemoryOperation(op="ADD", entity="user", relation="lives_in", value="Seattle", t_valid=timestamp)
                ]
            )

    pipe = MemLitePipeline(gate=_StubGate(), core=_StubCore(), use_conflict_reranker=True)
    pipe.store.add_atom(MemoryAtom(entity="user", relation="lives_in", value="Austin", t_valid="2025-01-01"))
    pipe.ingest_turn("I moved to Seattle", "2025-05-01")
    assert captured["probs"] is not None
    assert abs(captured["probs"][0] - 0.88) < 1e-6


def test_dpo_ref_policy_is_sft(monkeypatch, tmp_path):
    import peft
    from training.train_memcore_dpo import load_dpo_model_and_ref

    ckpt = tmp_path / "sft_lora"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text("{}")

    calls = []

    class _FakeMerged(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(4, 4)

    class _FakePeftSFT:
        @classmethod
        def from_pretrained(cls, path, torch_dtype=None):
            calls.append("load_sft_peft")
            return cls()

        def merge_and_unload(self):
            calls.append("merge_and_unload")
            return _FakeMerged()

    def _fake_get_peft_model(base, cfg):
        calls.append("attach_fresh_dpo_lora")
        return base

    monkeypatch.setattr(peft, "AutoPeftModelForCausalLM", _FakePeftSFT)
    monkeypatch.setattr(peft, "get_peft_model", _fake_get_peft_model)

    model, ref = load_dpo_model_and_ref(ckpt, {"use_lora": True}, torch.float32, "cpu")
    assert ref is None
    assert calls == ["load_sft_peft", "merge_and_unload", "attach_fresh_dpo_lora"]


def test_embedding_anchor_loss_zero_on_identical_embeddings():
    anchor = EmbeddingAnchorLoss()
    v = torch.randn(4, 768)
    assert abs(anchor(v, v.clone()).item()) < 1e-6

    drifted = v + torch.randn_like(v) * 0.5
    assert anchor(drifted, v).item() > 0.01


def test_phase_b_real_feature_extraction_and_state_gate_training():
    from training.train_memgate import extract_phase_b_features, train_phase_b_state_gate

    cfg = MemGateConfig(backbone="dummy", hidden_size=32, embedding_dim=16, max_seq_length=32)
    model = MemGateModel(cfg, encoder=_DummyEncoder(vocab_size=128, hidden_size=32))

    class _StubTok:
        def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
            n = len(texts)
            return {
                "input_ids": torch.randint(0, 128, (n, 8)),
                "attention_mask": torch.ones((n, 8), dtype=torch.long),
            }

    records = [
        {
            "turn_text": "I live in Austin",
            "timestamp": "2025-01-01",
            "candidates": [],
            "salience_label": 1,
            "state_change_label": 1,
            "is_write": 1,
        },
        {
            "turn_text": "Living in Austin is great",
            "timestamp": "2025-02-01",
            "candidates": [{"entity": "user", "relation": "lives_in", "value": "Austin"}],
            "salience_label": 1,
            "state_change_label": 0,
            "is_write": 0,
        },
    ]
    feats, sal_y, sg_y = extract_phase_b_features(model, records, _StubTok(), "cpu")
    assert feats.shape == (2, 4)
    sal_tau, sg_tau, metrics = train_phase_b_state_gate(
        model, feats, sg_y, feats, sg_y, sal_y, "cpu", epochs=3
    )
    assert 0.0 <= sal_tau <= 1.0
    assert 0.0 <= sg_tau <= 1.0
    assert "state_gate_recall" in metrics
