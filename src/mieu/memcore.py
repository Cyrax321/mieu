"""MemCore-600M: Atomic bi-temporal memory consolidator (Qwen3-0.6B, non-thinking mode)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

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
    "Do not emit prose or markdown."
)


def build_memcore_prompt(
    turn_text: str,
    timestamp: str,
    candidates: Sequence[MemoryAtom] | None = None,
    short_context: str = "",
    candidate_conflict_probs: Sequence[float] | None = None,
) -> str:
    """Construct deterministic prompt for MemCore-600M."""
    cand_lines: list[str] = []
    for idx, atom in enumerate(candidates or []):
        aid = atom.atom_id or "unknown"
        if candidate_conflict_probs is not None and idx < len(candidate_conflict_probs):
            cand_lines.append(
                f"- id={aid} (conflict_prob={candidate_conflict_probs[idx]:.2f}): {atom.to_compact_str()}"
            )
        else:
            cand_lines.append(f"- id={aid}: {atom.to_compact_str()}")
    cand_block = "\n".join(cand_lines) if cand_lines else "(none)"

    parts = [f"Timestamp: {timestamp}"]
    if short_context.strip():
        parts.append(f"Recent Context:\n{short_context.strip()}")
    parts.append(f"Candidate Memories:\n{cand_block}")
    parts.append(f"Current Turn:\n{turn_text.strip()}")
    return "\n\n".join(parts)


def format_chat_messages(
    turn_text: str,
    timestamp: str,
    candidates: Sequence[MemoryAtom] | None = None,
    short_context: str = "",
    target_json: str | None = None,
    candidate_conflict_probs: Sequence[float] | None = None,
) -> list[dict[str, str]]:
    """Format messages list compatible with Qwen3 chat template (enable_thinking=False)."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_memcore_prompt(
                turn_text, timestamp, candidates, short_context, candidate_conflict_probs
            ),
        },
    ]
    if target_json is not None:
        msgs.append({"role": "assistant", "content": target_json})
    return msgs


def _load_tokenizer_compat(target: str) -> Any:
    """Load AutoTokenizer while handling legacy/v5 extra_special_tokens list-vs-dict mismatches."""
    import json
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(target)
    except AttributeError as exc:
        if "keys" not in str(exc):
            raise
        p = Path(target)
        extra_map: dict[str, str] = {}
        cfg_path = p / "tokenizer_config.json"
        if p.is_dir() and cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw_extra = cfg.get("extra_special_tokens")
                if isinstance(raw_extra, list):
                    extra_map = {str(t): str(t) for t in raw_extra}
            except (json.JSONDecodeError, OSError):
                pass
        return AutoTokenizer.from_pretrained(target, extra_special_tokens=extra_map)


def load_causal_tokenizer(
    model_or_path: str | Path,
    default_backbone: str = "Qwen/Qwen3-0.6B",
):
    """Load tokenizer from checkpoint dir, falling back to adapter base_model or Qwen/Qwen3-0.6B."""
    import json

    path = Path(model_or_path)
    try:
        tok = _load_tokenizer_compat(str(model_or_path))
    except (ValueError, OSError, AttributeError, TypeError) as first_err:
        candidates: list[str] = []
        adapter_cfg = path / "adapter_config.json"
        if adapter_cfg.exists():
            try:
                base_name = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
                if base_name:
                    candidates.append(str(base_name))
            except (json.JSONDecodeError, OSError):
                pass
        for cand in (default_backbone, "Qwen/Qwen3-0.6B"):
            if cand and str(cand) != str(model_or_path) and str(cand) not in candidates:
                candidates.append(str(cand))

        last_err: Exception | None = first_err
        tok = None
        for fallback in candidates:
            if fallback == str(model_or_path):
                continue
            try:
                print(f"[MemCore] Checkpoint tokenizer incomplete at {path}; loading from {fallback}")
                tok = _load_tokenizer_compat(fallback)
                break
            except (ValueError, OSError, AttributeError, TypeError) as exc:
                last_err = exc
        if tok is None:
            raise last_err if last_err is not None else RuntimeError(f"Failed to load tokenizer from {model_or_path}")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class MemCoreEngine:
    """PyTorch/Transformers inference engine for MemCore-600M."""

    def __init__(
        self,
        model_or_path: str | Path,
        config: MemCoreConfig | None = None,
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self.config = config or MemCoreConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch_dtype or (torch.float16 if self.device == "cuda" else torch.float32)

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.tokenizer = load_causal_tokenizer(model_or_path, default_backbone=self.config.backbone)

        load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
        if self.device == "cuda":
            load_kwargs["attn_implementation"] = "sdpa"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(str(model_or_path), **load_kwargs).to(self.device)
        except (TypeError, ValueError):
            load_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(str(model_or_path), **load_kwargs).to(self.device)
        self.model.eval()

    def _render_prompt(
        self,
        turn_text: str,
        timestamp: str,
        candidates: Sequence[MemoryAtom] | None = None,
        short_context: str = "",
        candidate_conflict_probs: Sequence[float] | None = None,
    ) -> str:
        messages = format_chat_messages(
            turn_text,
            timestamp,
            candidates,
            short_context,
            candidate_conflict_probs=candidate_conflict_probs,
        )
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.config.enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def consolidate(
        self,
        turn_text: str,
        timestamp: str,
        candidates: Sequence[MemoryAtom] | None = None,
        short_context: str = "",
        candidate_conflict_probs: Sequence[float] | None = None,
    ) -> MemoryOperationBatch:
        """Run deterministic consolidation for a single turn."""
        import torch

        with torch.inference_mode():
            prompt = self._render_prompt(
                turn_text, timestamp, candidates, short_context, candidate_conflict_probs
            )
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_seq_length,
            ).to(self.device)

            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0.0,
                temperature=self.config.temperature if self.config.temperature > 0.0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            new_tokens = gen_ids[0, inputs["input_ids"].shape[1] :]
            raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            return parse_memory_operations(raw_text)

    def consolidate_batch(
        self,
        items: Sequence[tuple[str, str, Sequence[MemoryAtom] | None, str]],
    ) -> list[MemoryOperationBatch]:
        """Batch consolidation for multiple turns."""
        import torch

        if not items:
            return []
        with torch.inference_mode():
            prompts = [self._render_prompt(t, ts, c, ctx) for (t, ts, c, ctx) in items]
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
            ).to(self.device)

            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            results: list[MemoryOperationBatch] = []
            for row in gen_ids:
                raw_text = self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                results.append(parse_memory_operations(raw_text))
            return results
