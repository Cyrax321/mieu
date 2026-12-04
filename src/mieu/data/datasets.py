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
    conv_ids = sorted({str(r[conv_key]) for r in records})
    rng = random.Random(seed)
    rng.shuffle(conv_ids)
    n_val = max(1, int(len(conv_ids) * val_ratio)) if len(conv_ids) > 1 else 0
    val_set = set(conv_ids[:n_val])
    train_recs = [r for r in records if str(r[conv_key]) not in val_set]
    val_recs = [r for r in records if str(r[conv_key]) in val_set]
    return train_recs, val_recs


class MemGateDataset:
    """Dataset for MemGate-149M multi-task training (admission + conflict + retrieval)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 1024,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        turn_text = format_gate_input(
            rec["turn_text"],
            rec.get("timestamp", ""),
            prev_turns=rec.get("prev_turns"),
        )
        cands = rec.get("candidates", [])
        cand_text = (
            " | ".join(f"{c.get('entity')}:{c.get('relation')}={c.get('value')}" for c in cands[:3])
            if cands
            else "none"
        )
        pair_text = f"Turn: {turn_text} [SEP] Candidate: {cand_text}"
        return {
            "idx": idx,
            "turn_text": turn_text,
            "pair_text": pair_text,
            "is_write": int(rec["is_write"]),
            "salience_label": int(rec.get("salience_label", rec["is_write"])),
            "state_change_label": int(rec.get("state_change_label", rec["is_write"])),
            "state_features": list(rec.get("state_features", [0.0, 0.0, 0.0])),
            "has_conflict": int(rec.get("has_conflict", 0)),
        }


def make_memgate_collator(
    tokenizer: Any, max_length: int = 1024, pad_to_multiple_of: int | None = 8
):
    import torch

    def _tokenize(texts: list[str]):
        try:
            return tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                pad_to_multiple_of=pad_to_multiple_of,
                return_tensors="pt",
            )
        except TypeError:
            return tokenizer(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        turns = [b["turn_text"] for b in batch]
        pairs = [b["pair_text"] for b in batch]
        enc_t = _tokenize(turns)
        enc_p = _tokenize(pairs)
        return {
            "indices": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
            "input_ids": enc_t["input_ids"],
            "attention_mask": enc_t["attention_mask"],
            "conflict_input_ids": enc_p["input_ids"],
            "conflict_attention_mask": enc_p["attention_mask"],
            "is_write": torch.tensor([b["is_write"] for b in batch], dtype=torch.float32),
            "salience_label": torch.tensor([b["salience_label"] for b in batch], dtype=torch.float32),
            "state_change_label": torch.tensor([b["state_change_label"] for b in batch], dtype=torch.float32),
            "state_features": torch.tensor([b["state_features"] for b in batch], dtype=torch.float32),
            "has_conflict": torch.tensor([b["has_conflict"] for b in batch], dtype=torch.float32),
        }

    return collate


class MemCoreSFTDataset:
    """Output-masked SFT dataset for MemCore-600M with upfront batch pre-tokenization."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 2048,
        pretokenize: bool = True,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._cached: list[tuple[list[int], int]] | None = None
        self.lengths: list[int] = [
            len(r.get("turn_text", "")) + sum(len(str(c)) for c in r.get("candidates", [])) + len(r.get("target_json", ""))
            for r in records
        ]
        if pretokenize and records:
            if len(records) >= 1000:
                print(f"[MemCoreSFTDataset] Batch pre-tokenizing {len(records)} records...")
            self._pretokenize_all()

    def _render_pair(self, rec: dict[str, Any]) -> tuple[str, str]:
        cands = [MemoryAtom(**c) for c in rec.get("candidates", [])]
        prompt_msgs = format_chat_messages(rec["turn_text"], rec["timestamp"], cands)
        full_msgs = format_chat_messages(
            rec["turn_text"], rec["timestamp"], cands, target_json=rec["target_json"]
        )
        try:
            prompt_str = self.tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_str = self.tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            prompt_str = self.tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_str = self.tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )
        return prompt_str, full_str

    def _pretokenize_all(self, chunk_size: int = 1024) -> None:
        cached: list[tuple[list[int], int]] = []
        lengths: list[int] = []
        for start in range(0, len(self.records), chunk_size):
            chunk = self.records[start : start + chunk_size]
            pairs = [self._render_pair(r) for r in chunk]
            p_strs = [p for p, _ in pairs]
            f_strs = [f for _, f in pairs]
            try:
                p_encs = self.tokenizer(
                    p_strs, truncation=True, max_length=self.max_length, add_special_tokens=False
                )["input_ids"]
                f_encs = self.tokenizer(
                    f_strs, truncation=True, max_length=self.max_length, add_special_tokens=False
                )["input_ids"]
            except Exception:
                p_encs = [
                    self.tokenizer(s, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
                    for s in p_strs
                ]
                f_encs = [
                    self.tokenizer(s, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
                    for s in f_strs
                ]
            for p_ids, f_ids in zip(p_encs, f_encs):
                mask_len = min(len(p_ids), len(f_ids))
                cached.append((list(f_ids), mask_len))
                lengths.append(len(f_ids))
        self._cached = cached
        self.lengths = lengths

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        import torch

        if self._cached is not None:
            input_ids, mask_len = self._cached[idx]
        else:
            prompt_str, full_str = self._render_pair(self.records[idx])
            prompt_ids = self.tokenizer(
                prompt_str, truncation=True, max_length=self.max_length, add_special_tokens=False
            )["input_ids"]
            input_ids = self.tokenizer(
                full_str, truncation=True, max_length=self.max_length, add_special_tokens=False
            )["input_ids"]
            mask_len = min(len(prompt_ids), len(input_ids))

        attention_mask = [1] * len(input_ids)
        labels = [-100] * mask_len + list(input_ids[mask_len:])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def make_causal_lm_collator(pad_token_id: int, pad_to_multiple_of: int | None = 8):
    import torch

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].size(0) for b in batch)
        if pad_to_multiple_of and pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        input_ids, attention_mask, labels = [], [], []
        for b in batch:
            pad_len = max_len - b["input_ids"].size(0)
            input_ids.append(
                torch.cat([b["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            )
            attention_mask.append(
                torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
            )
            labels.append(
                torch.cat([b["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

    return collate


class BucketedBatchSampler:
    """Length-grouped batch sampler: minimizes padding waste on T4 without losing batch randomness."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        mega_batch_mult: int = 50,
    ) -> None:
        self.lengths = lengths
        self.batch_size = max(1, batch_size)
        self.seed = seed
        self.mega_batch_mult = mega_batch_mult
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        mega = self.batch_size * self.mega_batch_mult
        batches: list[list[int]] = []
        for i in range(0, len(indices), mega):
            pool = indices[i : i + mega]
            pool.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for j in range(0, len(pool), self.batch_size):
                batches.append(pool[j : j + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
