"""Loader for Apache-2.0 YuWangX/Memalpha-full with strict domain & contamination filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mieu.data.contamination import ContaminationFirewall
from mieu.schema import MemoryOperation, MemoryOperationBatch

_EXCLUDED_SOURCE_PREFIXES = ("icl_", "lme_")


def is_allowed_memalpha_source(data_source: str | None) -> bool:
    """Exclude icl_* (NLU classification) and lme_* (LongMemEval distribution) rows."""
    if not data_source:
        return True
    src = str(data_source).strip().lower()
    return not src.startswith(_EXCLUDED_SOURCE_PREFIXES)

