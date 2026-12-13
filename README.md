# MIEU (`MIEU-M1-Nano` & `MIEU-M1-Mini`)

[![Hugging Face Nano](https://img.shields.io/badge/🤗%20Hugging%20Face-MIEU--M1--Nano-blue)](https://huggingface.co/Cyrax321/MIEU-M1-Nano)
[![Hugging Face Mini](https://img.shields.io/badge/🤗%20Hugging%20Face-MIEU--M1--Mini-green)](https://huggingface.co/Cyrax321/MIEU-M1-Mini)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cyrax321/mieu/blob/main/notebooks/mieu_m1_colab_t4.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-lightgrey.svg)](LICENSE)

**MIEU** is an open-weight, Apache-2.0 bi-temporal agent memory model family designed for consumer CPU, edge, and low-VRAM GPU deployment. Instead of stuffing full conversation logs into context or overwriting facts destructively, MIEU decouples fast memory gating and hybrid retrieval (**MIEU-M1-Nano**) from structured bi-temporal state consolidation (**MIEU-M1-Mini**).

## Released Models

| Model | Category | Size | Formats | Hugging Face |
|:------|:---------|:----:|:--------|:-------------|
| **[`MIEU-M1-Nano`](https://huggingface.co/Cyrax321/MIEU-M1-Nano)** | Gatekeeper, Conflict Reranker & Dense Bi-Encoder | `149M` | FP32, FP16, ONNX | [Cyrax321/MIEU-M1-Nano](https://huggingface.co/Cyrax321/MIEU-M1-Nano) |
| **[`MIEU-M1-Mini`](https://huggingface.co/Cyrax321/MIEU-M1-Mini)** | Causal Bi-Temporal Consolidator (`E-R-V-T-v1`) | `600M` (`749M` pipeline) | FP32, FP16, GGUF (`F16`, `Q4_K_M`, `Q8_0`) | [Cyrax321/MIEU-M1-Mini](https://huggingface.co/Cyrax321/MIEU-M1-Mini) |

## Architecture

```mermaid
flowchart LR
    T["Turn + Timestamp + Context"] --> S1a["Stage 1a: MIEU-M1-Nano Salience & 256-d Bi-Encoder"]
    S1a -->|"e(x)"| RET["SQLite Hybrid Store (BM25 + Dense RRF, k=12)"]
    RET -->|"Top-12 candidates"| S15["Stage 1.5: MIEU-M1-Nano Conflict Reranker"]
    S15 -->|"Top-5 reranked + max conflict"| S1b["Stage 1b: 4-d State-Conditioned Novelty MLP"]
    S1b -->|"p_write < tau"| SKIP["Skip (NOOP)"]
    S1b -->|"p_write >= tau"| MINI["Stage 2: MIEU-M1-Mini (ADD / UPDATE / DELETE / NOOP)"]
    MINI --> VER["Schema & Temporal Consistency Verifier"]
    VER --> DB["Bi-Temporal SQLite Store (t_valid, t_invalid, t_ingested)"]
```

- **Stage 1a (`salience_head` & `embedding_proj`)**: Scores turn salience and projects `768`-d CLS hidden states to `256`-d L2-normalized embeddings.
- **Stage 1.5 (`conflict_head`)**: Cross-scores `(turn, candidate)` pairs to surface contradictions and rerank retrieved atoms.
- **Stage 1b (`state_gate_head`)**: A `4 -> 16 -> 1` GELU MLP conditioning write admission on both salience and store state to skip redundant writes.
- **Stage 2 (`MIEU-M1-Mini`)**: Emits deterministic `E-R-V-T-v1` JSON operations (`ADD`, `UPDATE`, `DELETE`, `NOOP`) with soft invalidation (`t_invalid <- t_turn`) for point-in-time queries.

## Mathematical Formulation

### 1. Hybrid RRF Retrieval & Conflict Reranking
The SQLite store fuses FTS5 BM25 ranks $r_{\text{bm25}}(d)$ and dense cosine ranks $r_{\text{dense}}(d)$ ($k=60$, $w_{\text{bm25}}=0.4$, $w_{\text{dense}}=0.6$), then reranks the top-12 candidates using pairwise conflict probability ($w_{\text{rrf}}=0.7$, $w_{\text{conf}}=0.3$):

$$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)}, \qquad \text{Score}(x, c) = w_{\text{rrf}} \cdot \widehat{\text{RRF}}(c) + w_{\text{conf}} \cdot p_{\text{conf}}(x, c)$$

### 2. State-Conditioned Novelty Gate (Stage 1b)

$$\mathbf{z} = \big[\ell_{\text{sal}}, \; \max_k \mathbf{e}(x)^\top \mathbf{e}(c_k), \; \max_k p_{\text{conf}}(x, c_k), \; \Delta_{\text{sim}}\big] \in \mathbb{R}^{4}, \qquad p_{\text{write}} = \sigma\big(\text{MLP}_{4\to 16\to 1}(\mathbf{z})\big)$$

### 3. Multi-Task Training Objectives
- **MIEU-M1-Nano (`MemGateMultiTaskLoss`)**: Asymmetric Focal Loss ($\alpha=0.65, \gamma=2.0$) for salience and state gating, BCE for conflict scoring, in-batch InfoNCE ($\tau=0.05$) for retrieval, and cosine teacher anchor ($w_{\text{anc}}=0.25$):

$$\mathcal{L}_{\text{Nano}} = \mathcal{L}_{\text{Focal}}^{\text{sal}} + \mathcal{L}_{\text{Focal}}^{\text{sg}} + 0.5\,\mathcal{L}_{\text{BCE}}^{\text{conf}} + 0.5\,\mathcal{L}_{\text{InfoNCE}} + 0.25\,\mathcal{L}_{\text{Anchor}}$$

- **MIEU-M1-Mini (`dpo_with_sft_loss`)**: Contrastive DPO ($\beta=0.1$) over offline + on-policy VO-DPO pairs with auxiliary SFT NLL regularization ($\lambda_{\text{SFT}}=0.05$):

$$\mathcal{L}_{\text{DPO+SFT}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{SFT}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{SFT}}(y_l \mid x)}\right)\right] + \lambda_{\text{SFT}} \, \mathcal{L}_{\text{NLL}}(\pi_\theta; y_w \mid x)$$

## Quickstart

### Run the published models (any device)

#### MIEU-M1-Nano — Python (gatekeeper / embeddings) or ONNX (no PyTorch needed)

```bash
git clone https://github.com/Cyrax321/mieu.git
cd mieu
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[train]"        # PyTorch path (CPU is enough)
# …or, for ONNX-only inference, the base install already includes onnxruntime:
# pip install -e .
```

```python
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from mieu.memgate import MemGateModel

model_dir = snapshot_download("Cyrax321/MIEU-M1-Nano")
# MemGateModel.from_pretrained loads a LOCAL directory containing memgate.pt
# (it does not accept a Hub repo id directly), hence the snapshot above.
gate = MemGateModel.from_pretrained(model_dir, map_location="cpu").eval()

from transformers import AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained(model_dir)
enc = tok("I moved from Austin to Seattle today.", return_tensors="pt")
with torch.no_grad():
    out = gate(**enc)
print("embedding shape:", out["embedding"].shape)  # torch.Size([1, 256])
```

ONNX path (Stage 1a salience + 256-d embeddings, Stage 1.5 conflict,
Stage 1b state gate) — no PyTorch required:

```python
import numpy as np
from tokenizers import Tokenizer
from mieu.memgate import ONNXMemGate

tok = Tokenizer.from_file("tokenizer.json")  # from the downloaded Nano repo
enc = tok.encode("I moved from Austin to Seattle today.")
input_ids = np.array([enc.ids], dtype=np.int64)
attention_mask = np.ones_like(input_ids)

onnx = ONNXMemGate(
    encode_onnx_path="onnx-int8/mieu_m1_nano_encode_fp32.onnx",
    conflict_onnx_path="onnx-int8/mieu_m1_nano_conflict_fp32.onnx",
    state_gate_onnx_path="onnx-int8/mieu_m1_nano_state_gate.onnx",
)
probs, logits, embeddings = onnx.predict(input_ids, attention_mask)
conflict_probs = onnx.predict_conflict(input_ids, attention_mask)
# Stage 1b state vector: [salience_logit, max_dense_sim, max_conflict_prob, sim_gap]
write_probs = onnx.predict_state_change(np.array([[logits[0], 0.5, 0.1, 0.2]], dtype=np.float32))
```

#### MIEU-M1-Mini — llama.cpp / Ollama (fastest on any machine)

```bash
# llama.cpp (MIEU-M1-Mini Q4_K_M, ~373 MiB)
llama-cli -hf Cyrax321/MIEU-M1-Mini:Q4_K_M -p "<turn prompt>" -n 512 --temp 0

# Ollama
ollama run hf.co/Cyrax321/MIEU-M1-Mini:Q4_K_M
```

> **Token budget:** Mini thinks out loud (`<think>…</think>`) before
> answering, so give it a generous budget (`-n 512`). At `-n 160` the
> reasoning block consumes the whole budget and no JSON is emitted.
> Independent testing found the output is wrapped in a list
> (`[{"subject": …}]`) rather than a bare object — parse accordingly.

### Local Development, Evaluation & CLI
```bash
pip install -e ".[train,export,eval,dev]"

# Run unit tests
PYTHONPATH=src:. pytest -v

# Standalone Evaluation (with baseline comparison)
PYTHONPATH=src:. python3 evaluation/evaluate.py \
  --model-dir outputs/mieu_release \
  --splits train val test \
  --batch-size 48 \
  --baseline-dir experiments/results \
  --output evaluation/results/combined_metrics.json

# CLI Usage
mieu --db memory.sqlite add --relation lives_in --value Seattle --t-valid 2025-04-01
mieu --db memory.sqlite query "Where does the user live?" --active-only
```

## Colab T4 Pipeline

The 10-cell [notebooks/mieu_m1_colab_t4.ipynb](notebooks/mieu_m1_colab_t4.ipynb) reproduces the full pipeline end-to-end on a Colab T4:

1. Mount Drive & configure secrets
2. Clone repo & install deps
3. Unit tests & real-dataset smoke test
4. Full dataset preparation (350 convs, real + synthetic)
5. Pre-training baselines (`EXP-001`: B0/B1 on LoCoMo, LongMemEval-S)
6. Train `MIEU-M1-Nano` (Phase A encoder + Phase B `state_gate`)
7. Train `MIEU-M1-Mini` (SFT -> VO-DPO pairs -> Contrastive DPO)
8. Setup `llama.cpp` & export all formats (HF, FP32, FP16, ONNX, GGUF)
9. Full batched evaluation with baseline comparison chart
10. Automated Hugging Face Hub publishing (isolated `Cyrax321/MIEU-M1-Nano` & `Cyrax321/MIEU-M1-Mini` repos)

---

## Technical Details & Backbones

| Component | Details |
|:----------|:--------|
| **MIEU-M1-Nano Backbone** | `Alibaba-NLP/gte-modernbert-base` (`768`-d CLS -> `256`-d projection, `1024` max tokens, AdamW `lr=3e-5`, `3` epochs) |
| **MIEU-M1-Mini Backbone** | `Qwen/Qwen3-0.6B` (`2048` max tokens, non-thinking mode; LoRA SFT `r=32, alpha=64` + Contrastive DPO `beta=0.1, lambda=0.05`) |
| **Training Dataset Mixture** | `nayohan/multi_session_chat`, `AlekseyKorshuk/persona-chat`, `YuWangX/Memalpha-full` (excluding `icl_*`/`lme_*`), and `MemSynth`, guarded by 13-gram `ContaminationFirewall` against held-out benchmarks |
| **License** | Apache-2.0 |

## Citation

```bibtex
@software{mieu_m1_2026,
  title={MIEU-M1: Lightweight Bi-Temporal Agent Memory Models},
  author={Cyrax321},
  year={2026},
  url={https://github.com/Cyrax321/mieu}
}
```
