"""Isolated Hugging Face Hub publisher for MIEU-M1-Nano and MIEU-M1-Mini."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any


def _format_eval_section(eval_summary: dict[str, Any] | None) -> str:
    """Format observed evaluation metrics without fabricating missing fields."""
    if not eval_summary:
        return (
            "_Evaluation metrics have not yet been attached to this bundle. "
            "Run `python3 evaluation/evaluate.py` and re-publish to populate this section._"
        )

    rows = []
    metric_labels = [
        ("train_accuracy", "Train Accuracy"),
        ("val_accuracy", "Validation Accuracy"),
        ("test_accuracy", "Test Accuracy"),
        ("macro_f1", "Macro F1"),
        ("binary_f1", "Binary F1"),
        ("token_f1", "Token F1"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("json_validity_rate", "JSON Schema Validity"),
        ("retrieval_recall_at_8", "Retrieval Recall@8"),
        ("mrr", "Mean Reciprocal Rank (MRR)"),
    ]
    for key, label in metric_labels:
        val = eval_summary.get(key)
        if isinstance(val, (int, float)):
            rows.append(f"| {label} | `{val:.4f}` |")

    table = (
        "| Metric | Score |\n|:-------|------:|\n" + "\n".join(rows) + "\n\n"
        if rows
        else ""
    )
    return f"{table}<details>\n<summary>Full Evaluation JSON</summary>\n\n```json\n{json.dumps(eval_summary, indent=2)}\n```\n\n</details>"


def build_hf_model_card(
    model_name: str,
    backbone: str,
    params_str: str,
    eval_summary: dict[str, Any] | None = None,
) -> str:
    """Generate structured Hugging Face README.md model card for a specific MIEU variant."""
    eval_section = _format_eval_section(eval_summary)

    if model_name == "MIEU-M1-Nano":
        return f"""---
language:
  - en
license: apache-2.0
library_name: transformers
pipeline_tag: feature-extraction
base_model:
  - {backbone}
base_model_relation: finetune
datasets:
  - nayohan/multi_session_chat
  - AlekseyKorshuk/persona-chat
  - YuWangX/Memalpha-full
tags:
  - mieu
  - agent-memory
  - bi-temporal
  - long-term-memory
  - rag
  - embeddings
  - retrieval
  - reranker
  - onnx
  - onnxruntime
  - modernbert
  - edge-ai
  - small-language-model
---

# MIEU-M1-Nano

**MIEU-M1-Nano** is the lightweight encoder-side gatekeeper, dense bi-encoder, and conflict reranker of the **MIEU** bi-temporal agent memory architecture. It filters conversational turns before expensive LLM consolidation, retrieves relevant historical memory atoms via hybrid lexical/dense search, scores candidate contradictions, and gates redundant writes in a single compact `149M` model.

## MIEU-M1 Model Family

| Model | Role | Size | Formats | Link |
|:------|:-----|:-----|:--------|:-----|
| **MIEU-M1-Nano** (this repo) | Gatekeeper, Conflict Reranker & Bi-Encoder | `149M` | FP32, FP16, ONNX | [`Cyrax321/MIEU-M1-Nano`](https://huggingface.co/Cyrax321/MIEU-M1-Nano) |
| **MIEU-M1-Mini** | Bi-Temporal JSON Consolidator (`E-R-V-T-v1`) | `600M` (`749M` pipeline) | FP32, FP16, GGUF | [`Cyrax321/MIEU-M1-Mini`](https://huggingface.co/Cyrax321/MIEU-M1-Mini) |
| **Source Code & Pipeline** | Training, SQLite Bi-Temporal Store & Eval | — | Python (`Apache-2.0`) | [`github.com/Cyrax321/mieu`](https://github.com/Cyrax321/mieu) |

## Model Summary

| Property | Specification |
|:---------|:--------------|
| **Model Variant** | `MIEU-M1-Nano` |
| **Model Category** | Multi-Task Memory Gatekeeper, Conflict Reranker & Dense Bi-Encoder |
| **Parameter Count** | {params_str} |
| **Hidden / Embedding Dim** | `768` hidden -> `256`-d L2-normalized projection |
| **Max Context Length** | `1024` tokens |
| **Distribution Formats** | PyTorch (`fp32/`, `fp16/`), ONNX (`onnx-int8/`), `memgate.pt` |
| **License** | Apache-2.0 |

## Architecture & Pipeline Role

MIEU decouples memory ingestion into a fast gating/retrieval front-end (**MIEU-M1-Nano**) and a structured consolidation back-end (**MIEU-M1-Mini**):

```mermaid
flowchart LR
    T["Turn + Timestamp + Context"] --> S1a["Stage 1a: Salience Head & 256-d Bi-Encoder"]
    S1a -->|"e(x)"| RET["SQLite Hybrid Store (BM25 + Dense RRF, k=12)"]
    RET -->|"Top-12 candidates"| S15["Stage 1.5: Pairwise Conflict Reranker"]
    S15 -->|"Top-5 reranked + max conflict"| S1b["Stage 1b: 4-d State-Conditioned Novelty MLP"]
    S1b -->|"p_write < tau"| SKIP["Skip (NOOP)"]
    S1b -->|"p_write >= tau"| CORE["Pass to MIEU-M1-Mini (Stage 2)"]
```

- **Stage 1a (`salience_head` & `embedding_proj`)**: Computes turn salience $\\ell_{{\\text{{sal}}}}$ and an L2-normalized `256`-d dense vector $\\mathbf{{e}}(x)$ from CLS-pooled representations.
- **Stage 1.5 (`conflict_head`)**: Cross-scores `(turn, candidate)` pairs to surface contradictions and compute $p_{{\\text{{conf}}}}(x, c)$ for reranking.
- **Stage 1b (`state_gate_head`)**: A `4 -> 16 -> 1` GELU MLP that conditions the final write decision on both turn salience and existing store state (preventing redundant writes when a fact is already captured).

## Mathematical Formulation

### 1. CLS Pooling & L2-Normalized Projection
Given token representations from the encoder, CLS pooling extracts $\\mathbf{{h}}_{{\\text{{cls}}}} = \\text{{Encoder}}(x)_{{[0]}} \\in \\mathbb{{R}}^{{768}}$ and projects it to a unit-norm retrieval space:

$$\\mathbf{{e}}(x) = \\frac{{W_p \\mathbf{{h}}_{{\\text{{cls}}}} + \\mathbf{{b}}_p}}{{\\|W_p \\mathbf{{h}}_{{\\text{{cls}}}} + \\mathbf{{b}}_p\\|_2}} \\in \\mathbb{{R}}^{{256}}$$

### 2. Hybrid RRF Retrieval & Conflict Reranking
The SQLite store fuses FTS5 BM25 ranks $r_{{\\text{{bm25}}}}(d)$ and dense cosine ranks $r_{{\\text{{dense}}}}(d)$ via weighted Reciprocal Rank Fusion ($k=60$, $w_{{\\text{{bm25}}}}=0.4$, $w_{{\\text{{dense}}}}=0.6$), then reranks the top-12 candidates using pairwise conflict probability ($w_{{\\text{{rrf}}}}=0.7$, $w_{{\\text{{conf}}}}=0.3$):

$$\\text{{RRF}}(d) = \\frac{{w_{{\\text{{bm25}}}}}}{{k + r_{{\\text{{bm25}}}}(d)}} + \\frac{{w_{{\\text{{dense}}}}}}{{k + r_{{\\text{{dense}}}}(d)}}, \\qquad \\text{{Score}}(x, c) = w_{{\\text{{rrf}}}} \\cdot \\widehat{{\\text{{RRF}}}}(c) + w_{{\\text{{conf}}}} \\cdot p_{{\\text{{conf}}}}(x, c)$$

### 3. State-Conditioned Novelty Gate
Stage 1b takes a 4-dimensional state feature vector $\\mathbf{{z}}$ combining salience logit, maximum dense similarity to retrieved candidates, maximum conflict probability, and top-1/top-2 similarity gap:

$$\\mathbf{{z}} = \\big[\\ell_{{\\text{{sal}}}}, \\; \\max_k \\mathbf{{e}}(x)^\\top \\mathbf{{e}}(c_k), \\; \\max_k p_{{\\text{{conf}}}}(x, c_k), \\; \\Delta_{{\\text{{sim}}}}\\big] \\in \\mathbb{{R}}^{{4}}, \\qquad p_{{\\text{{write}}}} = \\sigma\\big(\\text{{MLP}}_{{4\\to 16\\to 1}}(\\mathbf{{z}})\\big)$$

### 4. Multi-Task Training Objective
Trained jointly with Asymmetric Focal Loss ($\\alpha=0.65, \\gamma=2.0$) for salience and state gating, BCE for conflict scoring, in-batch InfoNCE ($\\tau=0.05$) for retrieval, and a cosine anchor loss to a frozen pretrained teacher ($w_{{\\text{{anc}}}}=0.25$):

$$\\mathcal{{L}}_{{\\text{{Focal}}}}(\\ell, y) = -\\alpha_t (1 - p_t)^{{\\gamma}} \\log(p_t), \\qquad \\mathcal{{L}}_{{\\text{{InfoNCE}}}} = -\\frac{{1}}{{B}}\\sum_{{i=1}}^B \\log \\frac{{\\exp(\\mathbf{{e}}_i^\\top \\mathbf{{e}}_i^+ / \\tau)}}{{\\sum_{{j=1}}^B \\exp(\\mathbf{{e}}_i^\\top \\mathbf{{e}}_j^+ / \\tau)}}$$

$$\\mathcal{{L}}_{{\\text{{Anchor}}}} = 1 - \\cos(\\mathbf{{h}}_{{\\text{{cls}}}}, \\mathbf{{h}}_{{\\text{{teacher}}}}), \\qquad \\mathcal{{L}}_{{\\text{{Nano}}}} = \\mathcal{{L}}_{{\\text{{Focal}}}}^{{\\text{{sal}}}} + \\mathcal{{L}}_{{\\text{{Focal}}}}^{{\\text{{sg}}}} + 0.5\\,\\mathcal{{L}}_{{\\text{{BCE}}}}^{{\\text{{conf}}}} + 0.5\\,\\mathcal{{L}}_{{\\text{{InfoNCE}}}} + 0.25\\,\\mathcal{{L}}_{{\\text{{Anchor}}}}$$

## Evaluation Summary

{eval_section}

## Quick Start

### With `transformers` (no extra repo required)
```python
import torch
from transformers import AutoModel, AutoTokenizer

repo_id = "Cyrax321/MIEU-M1-Nano"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
encoder = AutoModel.from_pretrained(repo_id).eval()

inputs = tokenizer("I moved from Austin to Seattle today.", return_tensors="pt")
with torch.inference_mode():
    cls_emb = encoder(**inputs).last_hidden_state[:, 0]
```

### With Full MIEU Pipeline ([github.com/Cyrax321/mieu](https://github.com/Cyrax321/mieu))
```python
from mieu.memgate import MemGateModel

gate = MemGateModel.from_pretrained("Cyrax321/MIEU-M1-Nano", map_location="cpu").eval()
```

---

## Technical Details & Backbone

| Detail | Value |
|:-------|:------|
| **Base Backbone** | `{backbone}` |
| **Training Datasets** | `nayohan/multi_session_chat`, `AlekseyKorshuk/persona-chat`, `YuWangX/Memalpha-full`, MIEU MemSynth |
| **Training Precision & Profile** | FP16 (`sdpa` attention, seed `42`) |
| **Optimizer & Schedule** | AdamW (`lr=3e-5`, `weight_decay=0.01`, `warmup_ratio=0.10`, `3` epochs, eff. batch `64`) |
| **Repository Contents** | Root HF weights (`memgate.pt`, `calibrated_thresholds.json`), `fp32/`, `fp16/`, `onnx-int8/`, `evaluation/`, `logs/`, `configs/` |
| **Author** | `Cyrax321` ([GitHub](https://github.com/Cyrax321/mieu)) |
| **Intended Scope & Limitations** | Designed for conversational agent memory gating and short-turn fact retrieval (`<= 1024` tokens). Threshold calibration (`calibrated_thresholds.json`) is tuned on the MIEU synthetic + dialogue distribution and may need recalibration for specialized domains. |

## Citation

```bibtex
@software{{mieu_m1_nano_2026,
  title={{MIEU-M1-Nano: Multi-Task Gatekeeper, Conflict Reranker and Dense Bi-Encoder for Bi-Temporal Agent Memory}},
  author={{Cyrax321}},
  year={{2026}},
  url={{https://huggingface.co/Cyrax321/MIEU-M1-Nano}}
}}
```
"""

    return f"""---
language:
  - en
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model:
  - {backbone}
base_model_relation: finetune
datasets:
  - nayohan/multi_session_chat
  - AlekseyKorshuk/persona-chat
  - YuWangX/Memalpha-full
tags:
  - mieu
  - agent-memory
  - bi-temporal
  - long-term-memory
  - structured-output
  - json
  - gguf
  - llama-cpp
  - ollama
  - dpo
  - qwen3
  - edge-ai
  - small-language-model
---

# MIEU-M1-Mini

**MIEU-M1-Mini** is the causal structured-consolidation model of the **MIEU** bi-temporal agent memory architecture. Given a conversational turn, timestamp, and candidate memories retrieved by [`MIEU-M1-Nano`](https://huggingface.co/Cyrax321/MIEU-M1-Nano), it emits deterministic `E-R-V-T-v1` JSON state transitions (`ADD`, `UPDATE`, `DELETE`, `NOOP`) to maintain a consistent, auditable bi-temporal knowledge store.

## MIEU-M1 Model Family

| Model | Role | Size | Formats | Link |
|:------|:-----|:-----|:--------|:-----|
| **MIEU-M1-Nano** | Gatekeeper, Conflict Reranker & Bi-Encoder | `149M` | FP32, FP16, ONNX | [`Cyrax321/MIEU-M1-Nano`](https://huggingface.co/Cyrax321/MIEU-M1-Nano) |
| **MIEU-M1-Mini** (this repo) | Bi-Temporal JSON Consolidator (`E-R-V-T-v1`) | `600M` (`749M` pipeline) | FP32, FP16, GGUF | [`Cyrax321/MIEU-M1-Mini`](https://huggingface.co/Cyrax321/MIEU-M1-Mini) |
| **Source Code & Pipeline** | Training, SQLite Bi-Temporal Store & Eval | — | Python (`Apache-2.0`) | [`github.com/Cyrax321/mieu`](https://github.com/Cyrax321/mieu) |

## Model Summary

| Property | Specification |
|:---------|:--------------|
| **Model Variant** | `MIEU-M1-Mini` |
| **Model Category** | Causal Bi-Temporal Memory Consolidator (`E-R-V-T-v1` JSON Generator) |
| **Parameter Count** | {params_str} |
| **Schema & Operations** | `E-R-V-T-v1` (`ADD`, `UPDATE`, `DELETE`, `NOOP`) |
| **Max Context Length** | `2048` tokens (non-thinking deterministic mode, `temperature=0.0`) |
| **Distribution Formats** | PyTorch HF (`fp32/`, `fp16/`), GGUF (`MIEU-M1-Mini-f16.gguf`, `Q4_K_M`, `Q8_0`) |
| **License** | Apache-2.0 |

## Architecture & Bi-Temporal Pipeline

**MIEU-M1-Mini** operates as Stage 2 of the MIEU memory system, downstream of `MIEU-M1-Nano` gating and SQLite hybrid retrieval:

```mermaid
flowchart LR
    G["MIEU-M1-Nano Gate & Top-5 Reranked Atoms"] --> P["Prompt (Turn + Timestamp + Candidate Atoms + Conflict Probs)"]
    P --> MINI["MIEU-M1-Mini (Causal Consolidator, non-thinking)"]
    MINI --> JSON["E-R-V-T-v1 JSON Batch: ADD / UPDATE / DELETE / NOOP"]
    JSON --> VER["Schema & Temporal Consistency Verifier"]
    VER --> DB["Bi-Temporal SQLite Store (t_valid, t_invalid, t_ingested)"]
```

Instead of overwriting facts destructively, every stored atom carries bi-temporal validity intervals $a = (\\text{{id}}, e, r, v, t_{{\\text{{valid}}}}, t_{{\\text{{invalid}}}}, t_{{\\text{{ingested}}}})$. An `UPDATE` or `DELETE` operation soft-invalidates the target atom by setting $t_{{\\text{{invalid}}}} \\leftarrow t_{{\\text{{turn}}}}$ while preserving historical facts for point-in-time queries ($t_{{\\text{{valid}}}} \\le t_q < t_{{\\text{{invalid}}}}$).

## Mathematical Formulation

### 1. Bi-Temporal State Transition Constraint
For a candidate batch $\\mathcal{{B}} = \\{{o_1, \\dots, o_m\\}}$ applied at turn timestamp $t_{{\\text{{turn}}}}$, the deterministic verifier enforces:
- `ADD`: $(e, r, v)$ must not duplicate an already-active atom ($t_{{\\text{{invalid}}}} = \\varnothing$).
- `UPDATE` / `DELETE`: `target_id` must reference an existing active atom, and temporal ordering $t_{{\\text{{valid}}}}(o) \\ge t_{{\\text{{valid}}}}(\\text{{target}})$ must hold.

### 2. Alignment Objective: Contrastive DPO with SFT Regularization
After LoRA Supervised Fine-Tuning (SFT), `MIEU-M1-Mini` is aligned using Contrastive Direct Preference Optimization (`dpo_with_sft_loss`, $\\beta=0.1$, $\\lambda_{{\\text{{SFT}}}}=0.05$) over offline contrastive pairs blended with on-policy Verifier-Guided DPO (VO-DPO) rollouts:

$$\\mathcal{{L}}_{{\\text{{DPO+SFT}}}}(\\theta) = -\\mathbb{{E}}_{{(x, y_w, y_l)}}\\!\\left[\\log \\sigma\\!\\left(\\beta \\log \\frac{{\\pi_\\theta(y_w \\mid x)}}{{\\pi_{{\\text{{SFT}}}}(y_w \\mid x)}} - \\beta \\log \\frac{{\\pi_\\theta(y_l \\mid x)}}{{\\pi_{{\\text{{SFT}}}}(y_l \\mid x)}}\\right)\\right] + \\lambda_{{\\text{{SFT}}}} \\, \\mathcal{{L}}_{{\\text{{NLL}}}}(\\pi_\\theta; y_w \\mid x)$$

where rejected rollouts $y_l$ are automatically tagged by the deterministic verifier for `json_invalid`, `duplicate_add`, `wrong_target_id`, `hallucinated_delete`, or `missing_update`.

## Evaluation Summary

{eval_section}

## Quick Start

### 1. Run GGUF Directly with `llama.cpp` or `Ollama`
```bash
# llama.cpp (Q4_K_M, ~373 MiB)
llama-cli -hf Cyrax321/MIEU-M1-Mini:Q4_K_M -p "<turn prompt>" -n 160 --temp 0

# Ollama
ollama run hf.co/Cyrax321/MIEU-M1-Mini:Q4_K_M
```

### 2. Run with `transformers` (no extra repo required)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "Cyrax321/MIEU-M1-Mini"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float16, device_map="auto").eval()

messages = [
    {{"role": "user", "content": "Timestamp: 2025-05-01\\nTurn: I moved from Austin to Seattle today."}}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 3. Run with Full MIEU Pipeline ([github.com/Cyrax321/mieu](https://github.com/Cyrax321/mieu))
```python
from mieu.memcore import MemCoreConfig, MemCoreEngine

engine = MemCoreEngine("Cyrax321/MIEU-M1-Mini", MemCoreConfig(temperature=0.0))
batch = engine.consolidate("I moved from Austin to Seattle today.", timestamp="2025-05-01", candidates=[])
print(batch.to_json())
```

---

## Technical Details & Backbone

| Detail | Value |
|:-------|:------|
| **Base Backbone** | `{backbone}` (merged SFT + DPO weights) |
| **Training Datasets** | `nayohan/multi_session_chat`, `AlekseyKorshuk/persona-chat`, `YuWangX/Memalpha-full`, MIEU MemSynth |
| **SFT Regime** | LoRA (`r=32`, `alpha=64`, `dropout=0.05`, all linear projections, `lr=1.5e-4`, `1` epoch, `max_seq_length=1024`) |
| **DPO / VO-DPO Regime** | LoRA (`beta=0.1`, `sft_reg_lambda=0.05`, `lr=2.0e-5`, `1` epoch, blended on-policy VO-DPO + offline contrastive pairs) |
| **Precision & Hardware Profile** | FP16, `sdpa` attention, gradient checkpointing, seed `42` |
| **Repository Contents** | Root HF weights (`model.safetensors`, `config.json`, tokenizer), `fp32/`, `fp16/`, `gguf/`, `evaluation/`, `logs/`, `configs/` |
| **Author** | `Cyrax321` ([GitHub](https://github.com/Cyrax321/mieu)) |
| **Intended Scope & Limitations** | Specialized for structured `E-R-V-T-v1` memory operations in non-thinking mode (`enable_thinking=false`); not intended for general open-ended chat or reasoning tasks. |

## Citation

```bibtex
@software{{mieu_m1_mini_2026,
  title={{MIEU-M1-Mini: Bi-Temporal Agent Memory Consolidator with Verifier-Guided DPO}},
  author={{Cyrax321}},
  year={{2026}},
  url={{https://huggingface.co/Cyrax321/MIEU-M1-Mini}}
}}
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
