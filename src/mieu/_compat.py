"""Runtime compatibility helpers for pure-PyTorch MIEU execution."""

from __future__ import annotations

import os
import sys


def configure_transformers_env() -> None:
    """Disable unused TF/Flax backends and guard against mismatched torchvision wheels."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
    os.environ.setdefault("USE_TORCH", "1")

    try:
        import torchvision  # noqa: F401
    except Exception:
        for mod_name in [k for k in list(sys.modules) if k == "torchvision" or k.startswith("torchvision.")]:
            sys.modules.pop(mod_name, None)
        try:
            import transformers.utils.import_utils as import_utils

            if hasattr(import_utils, "_torchvision_available"):
                import_utils._torchvision_available = False
        except Exception:
            pass
