"""Canonical E-R-V-T atomic memory schema, parser, and temporal validator."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

OpType = Literal["ADD", "UPDATE", "DELETE", "NOOP"]
ALLOWED_OPS: tuple[str, ...] = ("ADD", "UPDATE", "DELETE", "NOOP")

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})?)?$")


def format_gate_input(turn_text: str, timestamp: str, prev_turns: list[str] | None = None) -> str:
    """Format Stage-1 sliding context window: [CTX] prev1 | prev2 [TURN] [ts] turn."""
    ctx_list = [t.strip() for t in (prev_turns or [])[-2:] if t and t.strip()]
    turn_part = f"[TURN] [{timestamp}] {turn_text.strip()}" if timestamp else f"[TURN] {turn_text.strip()}"
    if ctx_list:
        return f"[CTX] {' | '.join(ctx_list)} {turn_part}"
    return turn_part


@dataclass
class MemoryAtom:
    """Canonical E-R-V-T atomic memory record with optional episodic fallback."""

    entity: str
    relation: str
    value: str
    t_valid: str
    t_invalid: str | None = None
    atom_id: str | None = None
    source_turn_id: str | None = None
    episodic_summary: str | None = None

    def to_compact_str(self) -> str:
        """Render atom as token-minimal canonical E-R-V-T string."""
        t_inv = self.t_invalid if self.t_invalid else "active"
        base = f"[{self.entity}|{self.relation}|{self.value}|{self.t_valid}..{t_inv}]"
        if self.episodic_summary:
            return f"{base} ({self.episodic_summary})"
        return base

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryOperation:
    """Single AUDN state-transition operation produced by MemCore."""

    op: OpType
    target_id: str | None = None
    entity: str = ""
    relation: str = ""
    value: str = ""
    t_valid: str = ""
    t_invalid: str | None = None
    episodic_summary: str | None = None

    def validate(self) -> list[str]:
        """Return list of schema validation errors (empty if valid)."""
        errors: list[str] = []
        if self.op not in ALLOWED_OPS:
            errors.append(f"Invalid op '{self.op}'; must be one of {ALLOWED_OPS}")
            return errors

        if self.op == "NOOP":
            return errors

        if self.op in ("UPDATE", "DELETE") and not self.target_id:
            errors.append(f"op '{self.op}' requires non-empty target_id")

        if self.op in ("ADD", "UPDATE"):
            for field_name in ("entity", "relation", "value", "t_valid"):
                val = getattr(self, field_name)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"op '{self.op}' requires non-empty '{field_name}'")

        if self.t_valid and not _ISO_DATE_RE.match(self.t_valid):
            errors.append(f"Invalid t_valid ISO timestamp: '{self.t_valid}'")
        if self.t_invalid and not _ISO_DATE_RE.match(self.t_invalid):
            errors.append(f"Invalid t_invalid ISO timestamp: '{self.t_invalid}'")

        return errors

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None or k == "target_id"}


@dataclass
class MemoryOperationBatch:
    """Batch of operations emitted for a single conversational turn."""

    operations: list[MemoryOperation] = field(default_factory=list)
    raw_text: str = ""

    @property
    def is_noop(self) -> bool:
        return not self.operations or all(op.op == "NOOP" for op in self.operations)

    def to_json(self) -> str:
        return json.dumps([op.to_dict() for op in self.operations], ensure_ascii=False)


def _extract_json_payload(raw_text: str) -> str:
    """Strip markdown fences or Qwen3 <think> blocks if present."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def parse_memory_operations(raw_text: str) -> MemoryOperationBatch:
    """Parse MemCore JSON output into validated MemoryOperationBatch."""
    payload = _extract_json_payload(raw_text)
    if not payload:
        raise ValueError("Empty MemCore output")

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in MemCore output: {exc}") from exc

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list or object, got {type(parsed).__name__}")

    ops: list[MemoryOperation] = []
    all_errors: list[str] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            all_errors.append(f"Item {idx} is not a JSON object")
            continue
        op = MemoryOperation(
            op=str(item.get("op", "")).upper(),  # type: ignore[arg-type]
            target_id=item.get("target_id"),
            entity=str(item.get("entity", "")),
            relation=str(item.get("relation", "")),
            value=str(item.get("value", "")),
            t_valid=str(item.get("t_valid", "")),
            t_invalid=item.get("t_invalid"),
            episodic_summary=item.get("episodic_summary"),
        )
        errs = op.validate()
        if errs:
            all_errors.extend([f"Item {idx}: {e}" for e in errs])
        ops.append(op)

    if all_errors:
        raise ValueError("Schema validation failed: " + "; ".join(all_errors))

    return MemoryOperationBatch(operations=ops, raw_text=raw_text)


def validate_temporal_consistency(
    existing_atoms: dict[str, MemoryAtom],
    batch: MemoryOperationBatch,
    turn_timestamp: str,
) -> list[str]:
    """Programmatically verify bi-temporal AUDN state transitions."""
    errors: list[str] = []
    active_triples = {
        (a.entity.lower(), a.relation.lower(), a.value.lower())
        for a in existing_atoms.values()
        if a.t_invalid is None
    }

    for op in batch.operations:
        if op.op == "NOOP":
            continue

        if op.op in ("UPDATE", "DELETE"):
            if op.target_id not in existing_atoms:
                errors.append(f"{op.op} references unknown target_id '{op.target_id}'")
                continue
            target = existing_atoms[op.target_id]
            if target.t_invalid is not None:
                errors.append(
                    f"{op.op} targets already-invalidated atom '{op.target_id}' "
                    f"(t_invalid={target.t_invalid})"
                )
            if op.op == "UPDATE" and op.t_valid < target.t_valid:
                errors.append(
                    f"UPDATE t_valid '{op.t_valid}' precedes target t_valid '{target.t_valid}'"
                )

        if op.op == "ADD":
            triple = (op.entity.lower(), op.relation.lower(), op.value.lower())
            if triple in active_triples:
                errors.append(f"ADD duplicates active triple {triple}")
            active_triples.add(triple)
            if op.t_valid > turn_timestamp:
                errors.append(
                    f"ADD t_valid '{op.t_valid}' is in the future vs turn '{turn_timestamp}'"
                )

    return errors
