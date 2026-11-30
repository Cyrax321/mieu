"""Automated Hugging Face Hub publisher for MIEU-M1-Nano and MIEU-M1-Mini."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any


def build_hf_model_card(
    model_name: str,
    backbone: str,
    params_str: str,
    eval_summary: dict[str, Any] | None = None,
) -> str:
    """Generate structured Hugging Face README.md model card for MIEU variants."""
    eval_block = json.dumps(eval_summary, indent=2) if eval_summary else "{}"
    return f"""---
license: apache-2.0
library_name: transformers
tags:
  - mieu
  - agent-memory
  - bi-temporal
  - onnx
  - gguf
---

# {model_name}

**{model_name}** is part of the **MIEU** open-weight bi-temporal agent memory model family.

## Model Details
- **Model Family**: MIEU
- **Model Variant**: {model_name}
- **Backbone**: `{backbone}`
- **Parameters**: {params_str}
- **License**: Apache-2.0

## Export Formats
- Root: Native Hugging Face weights (`model.safetensors`, `config.json`, tokenizer)
- `fp32/`: Full-precision weights
- `fp16/`: Half-precision weights
- `onnx-int8/`: ONNX FP32 & INT8 quantized graphs (`MIEU-M1-Nano`)
- `gguf/`: GGUF `Q4_K_M` and `Q8_0` (`MIEU-M1-Mini`)
- `evaluation/` & `logs/`: Benchmark reports and training history

## Evaluation Summary
```json
{eval_block}
```
"""


def upload_folder_with_retry(
    api: Any,
    folder_path: Path,
    repo_id: str,
    path_in_repo: str = ".",
    max_retries: int = 3,
) -> None:
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_folder(
                folder_path=str(folder_path),
                repo_id=repo_id,
                path_in_repo=path_in_repo,
                repo_type="model",
            )
            return
        except Exception as exc:
            if attempt == max_retries:
                raise
            print(f"[publish_hf] Upload retry {attempt}/{max_retries} for {repo_id}/{path_in_repo}: {exc}")
            time.sleep(2 ** attempt)


def publish_mieu_to_hf(
    hf_namespace: str,
    release_dir: str | Path = "outputs/mieu_release",
    token: str | None = None,
    private: bool = False,
) -> dict[str, Any]:
    """Publish MIEU-M1-Nano and MIEU-M1-Mini artifacts to Hugging Face Hub."""
    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[publish_hf] HF_TOKEN not set; skipping Hugging Face Hub upload (dry-run safe).")
        return {"status": "skipped_no_token", "repos": []}

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    rel = Path(release_dir)
    eval_summary = None
    eval_file = Path("experiments/results/eval_summary.json")
    if eval_file.exists():
        eval_summary = json.loads(eval_file.read_text(encoding="utf-8"))

    specs = [
        ("MIEU-M1-Nano", "Alibaba-NLP/gte-modernbert-base", "149M"),
        ("MIEU-M1-Mini", "Qwen/Qwen3-0.6B", "749M total (149M + 600M)"),
    ]
    published: list[str] = []

    for variant, backbone, params_str in specs:
        var_dir = rel / variant
        if not var_dir.exists():
            continue
        repo_id = f"{hf_namespace}/{variant}"
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        (var_dir / "README.md").write_text(
            build_hf_model_card(variant, backbone, params_str, eval_summary), encoding="utf-8"
        )
        if Path("LICENSE").exists():
            (var_dir / "LICENSE").write_text(Path("LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
        if (rel / "manifest.json").exists():
            (var_dir / "manifest.json").write_text((rel / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")

        upload_folder_with_retry(api, var_dir, repo_id, path_in_repo=".")
        for extra in ("evaluation", "experiments", "logs"):
            if Path(extra).exists():
                upload_folder_with_retry(api, Path(extra), repo_id, path_in_repo=extra)

        published.append(f"https://huggingface.co/{repo_id}")
        print(f"[publish_hf] Published -> https://huggingface.co/{repo_id}")

    return {"status": "published", "repos": published}


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish MIEU models to Hugging Face Hub")
    parser.add_argument("--namespace", type=str, required=True, help="HF username or org")
    parser.add_argument("--release-dir", type=str, default="outputs/mieu_release")
    parser.add_argument("--token", type=str, default=None, help="HF_TOKEN (or set env HF_TOKEN)")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    res = publish_mieu_to_hf(
        hf_namespace=args.namespace,
        release_dir=args.release_dir,
        token=args.token,
        private=args.private,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
