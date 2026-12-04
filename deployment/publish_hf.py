"""Isolated Hugging Face Hub publisher for MIEU-M1-Nano and MIEU-M1-Mini."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any


def build_hf_model_card(
    model_name: str,
    backbone: str,
    params_str: str,
    eval_summary: dict[str, Any] | None = None,
) -> str:
    """Generate structured Hugging Face README.md model card for a specific MIEU variant."""
    eval_block = json.dumps(eval_summary, indent=2) if eval_summary else "{}"
    if model_name == "MIEU-M1-Nano":
        formats_block = (
            "- Root: Native HF weights (`model.safetensors`, `config.json`, tokenizer, `memgate.pt`, `calibrated_thresholds.json`)\n"
            "- `fp32/`: Full-precision weights\n"
            "- `fp16/`: Half-precision weights\n"
            "- `onnx-int8/`: `mieu_m1_nano_encode_fp32.onnx`, `mieu_m1_nano_encode_int8.onnx`, "
            "`mieu_m1_nano_conflict_fp32.onnx`, `mieu_m1_nano_conflict_int8.onnx`, `mieu_m1_nano_state_gate.onnx`\n"
            "- `evaluation/`, `logs/`, `configs/`: Nano metrics, training logs, and model configs"
        )
    else:
        formats_block = (
            "- Root: Native HF weights (`model.safetensors`, `config.json`, tokenizer, `generation_config.json`)\n"
            "- `fp32/`: Full-precision weights\n"
            "- `fp16/`: Half-precision weights\n"
            "- `gguf/`: `MIEU-M1-Mini-Q4_K_M.gguf`, `MIEU-M1-Mini-Q8_0.gguf`\n"
            "- `evaluation/`, `logs/`, `configs/`: Mini metrics, SFT/VO-DPO logs, and configs"
        )

    return f"""---
license: apache-2.0
library_name: transformers
tags:
  - mieu
  - agent-memory
  - bi-temporal
---

# {model_name}

**{model_name}** is part of the **MIEU** open-weight bi-temporal agent memory model family.

## Model Details
- **Model Family**: MIEU
- **Model Variant**: {model_name}
- **Backbone**: `{backbone}`
- **Parameters**: {params_str}
- **License**: Apache-2.0

## Repository Contents
{formats_block}

## Evaluation Summary
```json
{eval_block}
```
"""


def stage_isolated_hf_bundle(
    variant: str,
    release_dir: str | Path,
    eval_dir: str | Path = "evaluation/results",
    logs_dir: str | Path = "logs",
    configs_dir: str | Path = "configs",
) -> Path | None:
    """Stage an isolated upload directory containing ONLY artifacts belonging to `variant`."""
    rel = Path(release_dir)
    var_dir = rel / variant
    if not var_dir.exists():
        return None

    stage_dir = rel / f"_hf_stage_{variant}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shutil.copytree(var_dir, stage_dir)

    if Path("LICENSE").exists():
        shutil.copy2("LICENSE", stage_dir / "LICENSE")

    # Variant-isolated configs
    cfg_dst = stage_dir / "configs"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    allowed_cfgs = (
        ("model.yaml", "training_t4.yaml")
        if variant == "MIEU-M1-Nano"
        else ("model.yaml", "training_t4.yaml", "evaluation.yaml")
    )
    for cname in allowed_cfgs:
        csrc = Path(configs_dir) / cname
        if csrc.exists():
            shutil.copy2(csrc, cfg_dst / cname)

    # Variant-isolated evaluation metrics
    eval_dst = stage_dir / "evaluation"
    eval_dst.mkdir(parents=True, exist_ok=True)
    metric_file = (
        Path(eval_dir) / ("nano_metrics.json" if variant == "MIEU-M1-Nano" else "mini_metrics.json")
    )
    eval_summary = None
    if metric_file.exists():
        shutil.copy2(metric_file, eval_dst / metric_file.name)
        eval_summary = json.loads(metric_file.read_text(encoding="utf-8"))

    # Variant-isolated logs (never mix Nano and Mini logs, never upload checkpoints/)
    logs_dst = stage_dir / "logs"
    logs_dst.mkdir(parents=True, exist_ok=True)
    allowed_log_prefixes = (
        ("train_nano", "export_variants")
        if variant == "MIEU-M1-Nano"
        else ("train_mini", "vodpo_pairs", "export_variants")
    )
    if Path(logs_dir).exists():
        for lp in Path(logs_dir).glob("*.log"):
            if lp.name.startswith(allowed_log_prefixes):
                shutil.copy2(lp, logs_dst / lp.name)

    backbone, params_str = (
        ("Alibaba-NLP/gte-modernbert-base", "149M")
        if variant == "MIEU-M1-Nano"
        else ("Qwen/Qwen3-0.6B", "749M total (149M + 600M)")
    )
    (stage_dir / "README.md").write_text(
        build_hf_model_card(variant, backbone, params_str, eval_summary), encoding="utf-8"
    )
    return stage_dir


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


def resolve_hf_namespace(hf_namespace: str | None = None, token: str | None = None) -> str | None:
    """Resolve HF username/org from explicit arg, HF_NAMESPACE env, or HF_TOKEN whoami()."""
    ns = (hf_namespace or os.environ.get("HF_NAMESPACE") or "").strip()
    if ns:
        return ns
    hf_token = (token or os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        return None
    from huggingface_hub import HfApi

    info = HfApi(token=hf_token).whoami()
    resolved = str(info.get("name") or "").strip()
    return resolved or None


def publish_mieu_to_hf(
    hf_namespace: str | None = None,
    release_dir: str | Path = "outputs/mieu_release",
    token: str | None = None,
    private: bool = False,
) -> dict[str, Any]:
    """Publish strictly isolated MIEU-M1-Nano and MIEU-M1-Mini repos to Hugging Face Hub."""
    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[publish_hf] HF_TOKEN not set; skipping Hugging Face Hub upload (dry-run safe).")
        return {"status": "skipped_no_token", "repos": []}

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    resolved_ns = (hf_namespace or os.environ.get("HF_NAMESPACE") or "").strip()
    if not resolved_ns:
        resolved_ns = str(api.whoami().get("name") or "").strip()
        if not resolved_ns:
            raise RuntimeError("Could not resolve Hugging Face username from HF_TOKEN; set HF_NAMESPACE explicitly.")
        print(f"[publish_hf] Auto-resolved HF_NAMESPACE={resolved_ns} from HF_TOKEN")
    published: list[str] = []

    for variant in ("MIEU-M1-Nano", "MIEU-M1-Mini"):
        stage_dir = stage_isolated_hf_bundle(variant, release_dir=release_dir)
        if stage_dir is None:
            continue
        repo_id = f"{resolved_ns}/{variant}"
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        upload_folder_with_retry(api, stage_dir, repo_id, path_in_repo=".")
        shutil.rmtree(stage_dir, ignore_errors=True)
        published.append(f"https://huggingface.co/{repo_id}")
        print(f"[publish_hf] Published isolated repo -> https://huggingface.co/{repo_id}")

    return {"status": "published", "repos": published}


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish isolated MIEU models to HF Hub")
    parser.add_argument(
        "--namespace",
        type=str,
        default=None,
        help="HF username or org (defaults to HF_NAMESPACE or auto-detected from HF_TOKEN)",
    )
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
