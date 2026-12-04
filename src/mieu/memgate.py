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

            import torch as _torch

            self.encoder = AutoModel.from_pretrained(
                config.backbone,
                attn_implementation=config.attn_implementation,
                torch_dtype=_torch.float32,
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

    def encode_pooled(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return pool_hidden(hidden, attention_mask, self.config.pooling_mode)

    def forward_state_gate(self, state_features: torch.Tensor) -> torch.Tensor:
        """Stage 1b: map [salience_logit, max_dense_sim, max_conflict_prob, sim_gap] -> write_logit."""
        return self.state_gate_head(state_features).squeeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        conflict_input_ids: torch.Tensor | None = None,
        conflict_attention_mask: torch.Tensor | None = None,
        state_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cls_hidden = self.encode_pooled(input_ids, attention_mask)
        dropped = self.dropout(cls_hidden)
        salience_logit = self.salience_head(dropped).squeeze(-1)
        embedding = F.normalize(self.embedding_proj(dropped), p=2, dim=-1)

        out: dict[str, torch.Tensor] = {
            "salience_logit": salience_logit,
            "admission_logit": salience_logit,
            "embedding": embedding,
            "cls_hidden": cls_hidden,
        }

        if conflict_input_ids is not None and conflict_attention_mask is not None:
            c_pooled = self.dropout(self.encode_pooled(conflict_input_ids, conflict_attention_mask))
            out["conflict_logit"] = self.conflict_head(c_pooled).squeeze(-1)

        if state_features is not None:
            z = torch.cat([salience_logit.unsqueeze(-1), state_features], dim=-1)
            out["write_logit"] = self.forward_state_gate(z)

        return out

    def save_pretrained(self, save_dir: str | Path) -> None:
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self.config.__dict__, "state_dict": self.state_dict()},
            path / "memgate.pt",
        )

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        encoder: nn.Module | None = None,
        map_location: str = "cpu",
        attn_implementation: str | None = None,
    ) -> MemGateModel:
        ckpt = torch.load(Path(load_dir) / "memgate.pt", map_location=map_location)
        cfg = MemGateConfig(**ckpt["config"])
        if attn_implementation is not None:
            cfg.attn_implementation = attn_implementation
        model = cls(cfg, encoder=encoder)
        model.load_state_dict(ckpt["state_dict"])
        return model


class ONNXMemGate:
    """Zero-PyTorch CPU inference wrapper for Stage 1a, Stage 1.5, and Stage 1b ONNX graphs."""

    def __init__(
        self,
        encode_onnx_path: str | Path,
        conflict_onnx_path: str | Path | None = None,
        state_gate_onnx_path: str | Path | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = providers or ["CPUExecutionProvider"]
        self.encode_session = ort.InferenceSession(
            str(encode_onnx_path), sess_options=opts, providers=prov
        )
        self.conflict_session = (
            ort.InferenceSession(str(conflict_onnx_path), sess_options=opts, providers=prov)
            if conflict_onnx_path is not None
            else None
        )
        self.state_gate_session = (
            ort.InferenceSession(str(state_gate_onnx_path), sess_options=opts, providers=prov)
            if state_gate_onnx_path is not None
            else None
        )

    def predict(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 1a: return (salience_probs, salience_logits, embeddings)."""
        logits, embeddings = self.encode_session.run(
            ["admission_logit", "embedding"],
            {
                "input_ids": input_ids.astype(np.int64),
                "attention_mask": attention_mask.astype(np.int64),
            },
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return probs, logits, embeddings

    def predict_conflict(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> np.ndarray:
        """Stage 1.5: return conflict probabilities for (turn, candidate) pairs."""
        if self.conflict_session is None:
            raise RuntimeError("ONNXMemGate was initialized without conflict_onnx_path")
        (logits,) = self.conflict_session.run(
            ["conflict_logit"],
            {
                "input_ids": input_ids.astype(np.int64),
                "attention_mask": attention_mask.astype(np.int64),
            },
        )
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    def predict_state_change(self, state_features: np.ndarray) -> np.ndarray:
        """Stage 1b: map z=[salience_logit, max_dense_sim, max_conflict_prob, sim_gap] -> prob."""
        if self.state_gate_session is None:
            raise RuntimeError("ONNXMemGate was initialized without state_gate_onnx_path")
        (logits,) = self.state_gate_session.run(
            ["write_logit"],
            {"state_features": state_features.astype(np.float32)},
        )
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))


class ONNXMemGateEncodeWrapper(nn.Module):
    """Stage-1a ONNX export wrapper."""

    def __init__(self, model: MemGateModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out: dict[str, Any] = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out["salience_logit"], out["embedding"]


class ONNXMemGateConflictWrapper(nn.Module):
    """Stage-1.5 ONNX export wrapper."""

    def __init__(self, model: MemGateModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        out: dict[str, Any] = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            conflict_input_ids=input_ids,
            conflict_attention_mask=attention_mask,
        )
        return out["conflict_logit"]


class ONNXMemGateStateWrapper(nn.Module):
    """Stage-1b ONNX export wrapper for the 4-d state-conditioned novelty MLP."""

    def __init__(self, model: MemGateModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, state_features: torch.Tensor) -> torch.Tensor:
        return self.model.forward_state_gate(state_features)
